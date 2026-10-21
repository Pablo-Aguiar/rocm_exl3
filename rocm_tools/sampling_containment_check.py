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
  ngram        the sampler raises under n-gram drafting (speculative path, several positions per round)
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


class InjectedError(ValueError):
    pass


class FailingSampler(DefaultSampler):
    def __init__(self, fail_at, error):
        super().__init__()
        self.calls = 0
        self.fail_at = fail_at
        self.error = error

    def forward(self, *args, **kwargs):
        self.calls += 1
        if self.calls == self.fail_at:
            raise self.error
        return super().forward(*args, **kwargs)


class FailingFilter(Filter):
    """Allows every token; raises from get_next_logit_mask on the fail_at-th call"""

    def __init__(self, tokenizer, fail_at, background):
        super().__init__(tokenizer, None, None, False)
        self.calls = 0
        self.fail_at = fail_at
        self.background = background

    def reset(self): pass
    def accept_token(self, token): pass
    def is_completed(self): return False
    def use_background_worker(self): return self.background

    def get_next_logit_mask(self):
        self.calls += 1
        if self.calls == self.fail_at:
            raise InjectedError(f"filter failure at call {self.calls}")
        return torch.zeros((1, self.vocab_size), dtype = self.logits_dtype)


def make_job_kwargs(tokenizer, scenario):
    """Job arguments for the three jobs, and the index of the one that fails"""
    jobs, failing = [], None
    for i, p in enumerate(PROMPTS):
        ids = tokenizer.encode(p, add_bos = True)
        kw = dict(input_ids = ids, max_new_tokens = NEW_TOKENS, seed = 100 + i, identifier = i)
        if i == 1:
            err = InjectedError(f"{scenario}: injected failure")
            if scenario in ("sampler", "ngram", "async"):
                kw["sampler"] = FailingSampler(FAIL_AT, err)
            elif scenario == "device":
                kw["sampler"] = FailingSampler(FAIL_AT, RuntimeError("HIP error: injected device failure"))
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


def run_sync(generator, cache, tokenizer, scenario):
    problems = []
    jobs, failing = make_job_kwargs(tokenizer, scenario)
    for kw in jobs:
        generator.enqueue(Job(**kw))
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
    if scenario == "ngram":
        drafted = sum(r.get("accepted_draft_tokens", 0) + r.get("rejected_draft_tokens", 0) for r in done.values())
        if not drafted:
            problems.append("no draft tokens: the speculative path was not exercised")
        else:
            print(f"      ngram: {drafted} draft tokens verified in the surviving jobs", flush = True)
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

    scenarios = ["sampler", "filter_bg", "filter_sync", "ngram", "async", "device"]
    if args.only:
        scenarios = [s for s in scenarios if s in args.only]
    failed = 0
    for s in scenarios:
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
                generator = Generator(
                    model = model, cache = cache, tokenizer = tokenizer,
                    ngram_match_min = 2 if s == "ngram" else 0,
                    num_draft_tokens = 4 if s == "ngram" else None,
                )
                problems = run_sync(generator, cache, tokenizer, s)
        except Exception:
            problems = ["raised:\n" + traceback.format_exc()]
        print(f"{'PASS' if not problems else 'FAIL'}  {s}", flush = True)
        for p in problems:
            print(f"      {p}", flush = True)
        failed += bool(problems)
    print("ALL PASS" if not failed else f"{failed} FAILED", flush = True)
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
