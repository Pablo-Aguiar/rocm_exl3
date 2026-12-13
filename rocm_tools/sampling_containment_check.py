#!/usr/bin/env python3
"""Per-job containment of sampling failures (PLAN F5), checked on a real model.

An exception raised while one job's logits are prepared or sampled (a filter, a custom sampler, a
penalty or stop-string step) must reach that job only: the other jobs in the batch finish, a later
request works, and the job's pages and recurrent state slot are returned. A device error stays
fatal. Before the fix the exception escaped Generator.iterate(), and AsyncGenerator latched it for
every later request.

Scenarios, each with three concurrent jobs where the middle one fails part-way:

  sampler      the job's sampler raises (single-token path)
  filter_bg    a background-worker filter raises in get_next_logit_mask
  filter_sync  a synchronous filter raises
  ngram        the sampler raises under n-gram drafting, at the second position of the batched
               window readback, in the first decode round
  ngram_filter a synchronous filter raises under n-gram drafting, in the serial window walk of the
               first decode round: its first mask forces the drafted token, so the job accepts it and
               the filter's second call (inside the window) raises

The n-gram scenarios use prompts ending in a repeated phrase, so the real n-gram drafter has a
non-empty window for all three jobs from the first decode round. A probe around iterate_gen records
each round's draft width, batch rows and whether the verify pass was read back yet; the failing
job's sampler or filter snapshots it when it raises, and the scenario fails unless the failure came
in a speculative round (width > 0) with all three jobs in the batch, at the expected position and
on the expected path (batched readback or serial walk).
  async        AsyncGenerator: the failing job's consumer gets the exception, the others finish,
               generator.error stays None, a later job works
  device       a RuntimeError naming a HIP error must escape iterate() (last: it ends the generator)

    rocm_tools/sampling_containment_check.py -m /path/to/model [-cs 8192]

Prints PASS/FAIL per scenario and exits 0 only if every one passes. Exits via os._exit(): processes
that load a model segfault in native teardown (see RDNA_NOTES.md).
"""

import argparse
import asyncio
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job, AsyncGenerator, AsyncJob
from exllamav3.generator.sampler import DefaultSampler
from exllamav3.generator.filter import Filter

NEW_TOKENS = 48
FAIL_AT = 12
PROMPTS = [
    "Q: Name the planets of the solar system in order.\nA:",
    "Q: Count from one to thirty in words, separated by commas.\nA: one, two, three, four, five, six,",
    "Q: Briefly explain why the sky is blue.\nA:",
]
# Each ends in three periods of a phrase of at least four tokens: the suffix matches one period back, so the
# n-gram draft is the next period's first tokens (window num_draft_tokens) for every job in the first round
NGRAM_PROMPTS = [
    "Repeat the list.\nA: apple, banana, cherry, grape, apple, banana, cherry, grape, apple, banana, cherry, grape,",
    "Repeat the colors.\nA: red, green, blue, yellow, red, green, blue, yellow, red, green, blue, yellow,",
    "Repeat the days.\nA: Monday, Tuesday, Wednesday, Thursday, Monday, Tuesday, Wednesday, Thursday, Monday, Tuesday, Wednesday, Thursday,",
]
NGRAM_DRAFT_TOKENS = 4


class RoundProbe:
    """Wraps generator.iterate_gen and _sync_verify_pass to record, per round: the round number, the draft
    width (0 on the single-token path), the batch's jobs in row order, the draft tensor and whether the verify
    pass was read back yet (False in the batched readback's pass 1, True in the serial walk)"""

    def __init__(self, generator):
        self.generator = generator
        self.round = 0
        self.width = 0
        self.jobs = []
        self.draft = None
        self.synced = False
        self.widths = []
        iterate_gen = generator.iterate_gen
        sync = generator._sync_verify_pass

        def probe_iterate_gen(results, draft_tokens = None):
            self.jobs = [j for j in generator.active_jobs if j.is_prefill_done()]
            if not self.jobs:
                # Nothing samples in a round without decoding jobs; round 1 is the first decode round
                return iterate_gen(results, draft_tokens)
            self.round += 1
            self.width = 0 if draft_tokens is None else draft_tokens.shape[-1]
            self.draft = None if draft_tokens is None else draft_tokens[:len(self.jobs)].cpu()
            self.synced = False
            self.widths.append((self.width, len(self.jobs)))
            return iterate_gen(results, draft_tokens)

        def probe_sync(*args, **kwargs):
            self.synced = True
            return sync(*args, **kwargs)

        generator.iterate_gen = probe_iterate_gen
        generator._sync_verify_pass = probe_sync

    def snapshot(self, job, position):
        return dict(round = self.round, width = self.width, rows = len(self.jobs),
                    in_batch = any(j is job for j in self.jobs), position = position,
                    path = "serial" if self.synced else "batched")


class InjectedError(ValueError):
    pass


class FailingSampler(DefaultSampler):
    def __init__(self, fail_at, error):
        super().__init__()
        self.calls = 0
        self.fail_at = fail_at
        self.error = error
        self.probe = None
        self.failed_in = None
        self._round = None
        self._round_calls = 0

    def forward(self, *args, **kwargs):
        self.calls += 1
        if self.probe is not None:
            if self._round != self.probe.round:
                self._round, self._round_calls = self.probe.round, 0
            self._round_calls += 1
        if self.calls == self.fail_at:
            if self.probe is not None:
                # Position in the window: the sampler runs once per position (pass 1 launches all of them)
                self.failed_in = self.probe.snapshot(self.probe_job, self._round_calls - 1)
            raise self.error
        return super().forward(*args, **kwargs)


class FailingFilter(Filter):
    """
    Allows every token and raises from get_next_logit_mask on the fail_at-th call. With force_draft (and a
    probe), each mask before the failing call allows only the job's drafted token at the position it is for,
    so the job accepts it and the next call comes from inside the window
    """

    def __init__(self, tokenizer, fail_at, background, force_draft = False):
        super().__init__(tokenizer, None, None, False)
        self.calls = 0
        self.fail_at = fail_at
        self.background = background
        self.force_draft = force_draft
        self.probe = None
        self.failed_in = None
        self.forced = []
        self._round = None
        self._round_calls = 0

    def reset(self): pass
    def accept_token(self, token): pass
    def is_completed(self): return False
    def use_background_worker(self): return self.background

    def get_next_logit_mask(self):
        self.calls += 1
        position = None
        if self.probe is not None:
            if self._round != self.probe.round:
                self._round, self._round_calls = self.probe.round, 0
            self._round_calls += 1
            # The first call of a round is the mask for window position 0; each accepted draft token adds one
            position = self._round_calls - 1
        if self.calls == self.fail_at:
            if self.probe is not None:
                self.failed_in = self.probe.snapshot(self.job, position)
            raise InjectedError(f"filter failure at call {self.calls}")
        mask = torch.zeros((1, self.vocab_size), dtype = self.logits_dtype)
        if self.force_draft and self.probe is not None and self.probe.width > position:
            rows = [i for i, j in enumerate(self.probe.jobs) if j is self.job]
            if rows:
                token = int(self.probe.draft[rows[0], position].item())
                mask.fill_(float("-inf"))
                mask[0, token] = 0
                self.forced.append((self.probe.round, position, token))
        return mask


def make_job_kwargs(tokenizer, scenario):
    """Job arguments for the three jobs, and the index of the one that fails"""
    jobs, failing = [], None
    prompts = NGRAM_PROMPTS if scenario.startswith("ngram") else PROMPTS
    for i, p in enumerate(prompts):
        ids = tokenizer.encode(p, add_bos = True)
        kw = dict(input_ids = ids, max_new_tokens = NEW_TOKENS, seed = 100 + i, identifier = i)
        if i == 1:
            err = InjectedError(f"{scenario}: injected failure")
            if scenario == "ngram":
                # Second sampler call of the first decode round: position 1 of the batched readback's pass 1
                kw["sampler"] = FailingSampler(2, err)
            elif scenario in ("sampler", "async"):
                kw["sampler"] = FailingSampler(FAIL_AT, err)
            elif scenario == "device":
                kw["sampler"] = FailingSampler(FAIL_AT, RuntimeError("HIP error: injected device failure"))
            elif scenario == "ngram_filter":
                # Call 1 is the first round's position-0 mask and forces the drafted token; call 2 follows its
                # acceptance, inside the window of the serial walk
                kw["sampler"] = DefaultSampler()
                kw["filters"] = [FailingFilter(tokenizer, 2, background = False, force_draft = True)]
            else:
                kw["sampler"] = DefaultSampler()
                kw["filters"] = [FailingFilter(tokenizer, FAIL_AT, background = scenario == "filter_bg")]
            failing = i
        else:
            kw["sampler"] = DefaultSampler()
        jobs.append(kw)
    return jobs, failing


def resources(generator, cache):
    pt = generator.pagetable
    slots = len(cache.free_list) if getattr(cache, "num_slots", 0) else None
    return pt.num_unreferenced_pages(), pt.max_pages, slots, getattr(cache, "num_slots", None)


def check_resources(generator, cache, problems):
    free, total, slots, num_slots = resources(generator, cache)
    if free != total:
        problems.append(f"{total - free} of {total} pages still referenced")
    if num_slots and slots != num_slots:
        problems.append(f"{num_slots - slots} of {num_slots} recurrent state slots not returned")


# Where each n-gram scenario's injected failure must come from
EXPECTED_FAILURE = {
    "ngram": dict(round = 1, position = 1, path = "batched"),
    "ngram_filter": dict(round = 1, position = 1, path = "serial"),
}


def run_sync(generator, cache, tokenizer, scenario):
    problems = []
    jobs, failing = make_job_kwargs(tokenizer, scenario)
    probe = RoundProbe(generator) if scenario in EXPECTED_FAILURE else None
    injector = None
    for kw in jobs:
        job = Job(**kw)
        if probe is not None and kw["identifier"] == failing:
            injector = kw["filters"][0] if kw.get("filters") else kw["sampler"]
            injector.probe = probe
            injector.probe_job = job
        generator.enqueue(job)
    done, errors = {}, {}
    while generator.num_remaining_jobs():
        for r in generator.iterate():
            idx = r.get("identifier", r["job"].identifier)
            if r["stage"] == "error":
                errors[idx] = r["error"]
            elif r.get("eos"):
                done[idx] = r
    if set(errors) != {failing}:
        problems.append(f"error results for {sorted(errors)}, expected [{failing}]")
    elif not isinstance(errors[failing], InjectedError):
        problems.append(f"job {failing} got {errors[failing]!r}, not the injected exception")
    for i in range(len(jobs)):
        if i == failing: continue
        if i not in done:
            problems.append(f"job {i} did not finish")
        elif done[i]["new_tokens"] < 1:
            problems.append(f"job {i} finished with {done[i]['new_tokens']} tokens")
    if probe is not None:
        # The failure itself must come from a speculative round with the three jobs batched, at the expected
        # window position and path; the survivors' later drafts alone prove nothing about it
        where = injector.failed_in
        expected = EXPECTED_FAILURE[scenario]
        if where is None:
            problems.append(f"the injected failure never fired (rounds: {probe.widths})")
        else:
            print(f"      {scenario}: failed in {where}; first rounds (width, rows): {probe.widths[:4]}", flush = True)
            if where["width"] < 1:
                problems.append(f"failure on the single-token path, not in a draft window: {where}")
            if where["rows"] != len(jobs) or not where["in_batch"]:
                problems.append(f"failure with {where['rows']} rows in the batch, expected {len(jobs)}: {where}")
            for k, v in expected.items():
                if where[k] != v:
                    problems.append(f"failure {k} {where[k]!r}, expected {v!r}: {where}")
            if where["position"] is not None and where["width"] and where["position"] > where["width"]:
                problems.append(f"failure position past the window: {where}")
        if scenario == "ngram_filter":
            if not any(r == expected["round"] and p == 0 for r, p, _ in injector.forced):
                problems.append(f"the filter never forced the drafted token: {injector.forced}")
        drafted = sum(r.get("accepted_draft_tokens", 0) + r.get("rejected_draft_tokens", 0) for r in done.values())
        if not drafted:
            problems.append("no draft tokens in the surviving jobs after the failure")
    check_resources(generator, cache, problems)

    # A later request works
    out = generator.generate(PROMPTS[0], max_new_tokens = 16, sampler = DefaultSampler(), add_bos = True,
                             completion_only = True)
    if not out:
        problems.append("follow-up generate() returned nothing")
    check_resources(generator, cache, problems)
    return problems


async def run_async(model, cache, tokenizer):
    problems = []
    ag = AsyncGenerator(model = model, cache = cache, tokenizer = tokenizer)
    jobs, failing = make_job_kwargs(tokenizer, "async")

    async def consume(kw):
        aj = AsyncJob(ag, **kw)
        n = 0
        try:
            async for r in aj:
                if r.get("eos"):
                    n = r["new_tokens"]
            return ("ok", n)
        except Exception as e:
            return ("error", e)

    results = await asyncio.gather(*(consume(j) for j in jobs))
    for i, (kind, val) in enumerate(results):
        if i == failing:
            if kind != "error" or not isinstance(val, InjectedError):
                problems.append(f"async job {i}: {kind} {val!r}, expected the injected exception")
        elif kind != "ok" or val < 1:
            problems.append(f"async job {i}: {kind} {val!r}")
    if ag.error is not None:
        problems.append(f"AsyncGenerator.error latched: {ag.error!r}")
    follow = await consume(make_job_kwargs(tokenizer, "sampler")[0][0])
    if follow[0] != "ok":
        problems.append(f"follow-up async job: {follow}")
    check_resources(ag.generator, cache, problems)
    await ag.close()
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model_dir", required = True)
    ap.add_argument("-cs", "--cache_size", type = int, default = 8192)
    ap.add_argument("--only", nargs = "*", default = None)
    args = ap.parse_args()

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    tokenizer = Tokenizer.from_config(config)
    # History for the n-gram scenario's drafts (recurrent models keep one state per draft position)
    cache = Cache(model, max_num_tokens = args.cache_size, max_batch_size = 4, max_history = 4)
    model.load(progressbar = False)
    print(f" -- {os.path.basename(args.model_dir.rstrip('/'))}, cache {args.cache_size}", flush = True)

    scenarios = ["sampler", "filter_bg", "filter_sync", "ngram", "ngram_filter", "async", "device"]
    if args.only:
        scenarios = [s for s in scenarios if s in args.only]
    failed = 0
    for s in scenarios:
        generator = None
        try:
            if s == "async":
                problems = asyncio.run(run_async(model, cache, tokenizer))
            elif s == "device":
                generator = Generator(model = model, cache = cache, tokenizer = tokenizer)
                try:
                    run_sync(generator, cache, tokenizer, "device")
                    problems = ["the device error did not escape iterate()"]
                except RuntimeError as e:
                    problems = [] if "HIP error: injected" in str(e) else [f"unexpected error {e!r}"]
            else:
                ngram = s.startswith("ngram")
                generator = Generator(
                    model = model, cache = cache, tokenizer = tokenizer,
                    ngram_match_min = 2 if ngram else 0,
                    num_draft_tokens = NGRAM_DRAFT_TOKENS if ngram else None,
                )
                problems = run_sync(generator, cache, tokenizer, s)
        except Exception:
            problems = ["raised:\n" + traceback.format_exc()]
        finally:
            # Each scenario builds its own generator over the shared cache; release the retired one's host
            # buffers (recurrent checkpoint cache, pinned staging, filter pool) before the next
            if generator is not None:
                generator.close()
        print(f"{'PASS' if not problems else 'FAIL'}  {s}", flush = True)
        for p in problems:
            print(f"      {p}", flush = True)
        failed += bool(problems)
    print("ALL PASS" if not failed else f"{failed} FAILED", flush = True)
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
