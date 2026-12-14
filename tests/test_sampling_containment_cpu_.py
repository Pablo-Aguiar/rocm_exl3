"""
Per-job containment of sampling failures in Generator.iterate_gen (L-020, PLAN F5), on the CPU.

The real iterate_gen runs over stub jobs and a stub model: each batch row's logits hold the row
index, so a job that samples another job's row, or compares its draft against another row, is
caught. One job in three fails in its sync filter, background filter, past IDs, sampler or
stop-string step, on the single-token path and on the speculative path (batched readback and
serial walk, at the first position and mid-window). The failing job alone gets an error result and
is released; the others sample their own rows and accept their whole draft window. Device errors,
non-finite logits and BaseExceptions still escape iterate_gen. No GPU or model needed; the
model-level check is rocm_tools/sampling_containment_check.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

import exllamav3.generator.generator as gen_mod
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import NonFiniteLogits

pytestmark = pytest.mark.nogpu

VOCAB = 8
TOKEN_BASE = 100


class Injected(ValueError):
    pass


_pools = []


@pytest.fixture(autouse = True)
def _close_filter_pools():
    """Shut down every stub generator's filter pool, so no worker thread outlives its test"""
    yield
    while _pools:
        _pools.pop().shutdown(wait = True)


class StubFilter:
    """Allows everything; raises from get_next_logit_mask on its fail_at-th call when armed"""

    def __init__(self, background, fail_at = None, error = None):
        self.background = background
        self.fail_at = fail_at
        self.error = error
        self.calls = 0
        self.is_active = True
        self.trigger_token = None

    def use_background_worker(self):
        return self.background

    def get_next_logit_mask(self):
        self.calls += 1
        if self.fail_at is not None and self.calls == self.fail_at:
            raise self.error
        return torch.zeros((1, VOCAB), dtype = torch.half)


class StubSeq:
    def __init__(self):
        self.kv_position = 4
        # Two ids past kv_position: iterate_gen takes the general get_input_ids_list path, not the native
        # single-token staging
        self.sequence_ids = [0] * 6
        self.block_index_tensor = torch.zeros((1, 16), dtype = torch.int32)


class StubJob:
    """
    fail_in: "receive_logits", "receive_sample", "past_ids" or None, raising `error` on the fail_at-th call
    of that step. Filters are passed in. Samples TOKEN_BASE + its own batch row
    """

    def __init__(self, name, row, filters = (), fail_in = None, fail_at = 1, error = None, max_new_tokens = 64):
        self.identifier = name
        self.serial_number = row
        self.row = row
        self.filters = list(filters)
        self.fail_in = fail_in
        self.fail_at = fail_at
        self.error = error if error is not None else Injected(f"{name}: injected")
        self.calls = {}
        self.max_new_tokens = max_new_tokens
        self.sequences = [StubSeq()]
        self.logit_masks = []
        self.filter_futures = []
        self.new_tokens = 0
        self.min_new_tokens = 0
        self.checkpoint = None
        self.forced_ids = None
        self.checkpoint_rewound = False
        self.sampler = SimpleNamespace(reqs_past_ids = False)
        self.rng = random.Random(row)
        self.time_first_token = 0.0
        self.embeddings = []
        self.alt_rope_offset = 0
        self.recurrent_state = None
        self.accepted_draft_tokens = 0
        self.rejected_draft_tokens = 0
        self.draft_stats = []
        self.tokens = []
        self.rows_seen = []
        self.deallocated = False
        self.committed = False

    def _step(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.fail_in == name and self.calls[name] == self.fail_at:
            raise self.error

    # Batch setup
    def is_prefill_done(self): return True
    def get_max_seq_len(self): return 64
    def is_stash_boundary(self): return False

    def get_input_ids_list(self, draft_tokens, idx, add_to_cache = False):
        w = 1 + (draft_tokens.shape[-1] if draft_tokens is not None else 0)
        return [torch.zeros((1, w), dtype = torch.long)]

    # Masks and past IDs, as Job.prepare_logit_mask consumes them
    def prepare_logit_mask(self):
        f_idx = 0
        for f in self.filters:
            if not f.is_active: continue
            if f.use_background_worker():
                self.filter_futures[f_idx].result()
            f_idx += 1
        self.filter_futures.clear()
        self.logit_masks.clear()

    def prepare_sampling_past_ids(self):
        self._step("past_ids")

    # Sampling
    def receive_logits(self, logits):
        self._step("receive_logits")
        self.rng.randint(0, (1 << 32) - 1)
        self.rows_seen.append(int(logits.flatten()[0].item()))
        return torch.tensor([[TOKEN_BASE + self.row]]), None, None, None

    def receive_sample(self, logits, next_token, next_k_tokens, next_k_probs, next_prob, results):
        self._step("receive_sample")
        token = next_token.view(-1)[0].item()
        self.tokens.append(token)
        self.new_tokens += 1
        eos = self.new_tokens >= self.max_new_tokens
        results.append({"job": self, "stage": "streaming", "eos": eos, "serial": self.serial_number,
                         "identifier": self.identifier})
        return eos, torch.tensor([token]), False

    # Release
    def deallocate_pages(self): self.deallocated = True
    def commit_recurrent_checkpoint(self): self.committed = True


def make_generator(jobs, monkeypatch, W = 1):
    """A Generator over the stub jobs: forward returns, for row r, W positions of logits all equal to r"""
    monkeypatch.setattr(gen_mod, "ext", SimpleNamespace(generator_stage_decode = lambda *a: None))
    gen = Generator.__new__(Generator)
    gen.active_jobs = list(jobs)
    gen.pending_jobs = []
    gen.cache = None
    gen.draft_cache = None
    gen.draft_model = None
    gen.dflash_draft = False
    gen.mtp_draft = False
    gen.draft_recurrent = False
    gen.draft_calibrator = None
    gen._draft_conf_round = None
    gen.target_recurrent = False
    gen.recurrent_cache = None
    gen.sparse_head = None
    gen.prev_ids = None
    gen.record_draft_stats = True
    gen.filter_pool = ThreadPoolExecutor(max_workers = 1)
    _pools.append(gen.filter_pool)
    gen.sample_pinned = torch.empty((32, 1), dtype = torch.long)
    gen.draft_sample_pinned = torch.empty((32, 8), dtype = torch.long)
    gen.forward_rows = []

    def forward(input_ids, params):
        rows = input_ids.shape[0]
        gen.forward_rows.append(rows)
        return torch.arange(rows, dtype = torch.float).view(rows, 1, 1).expand(rows, W, VOCAB).contiguous()

    prefetched = []
    gen.prefetched = prefetched
    gen.model = SimpleNamespace(caps = {}, forward = forward, prefetch_tokens = prefetched.extend)

    def stage_arena(rows, width, with_positions):
        return None, (torch.zeros((rows, width), dtype = torch.int32), torch.zeros(rows, dtype = torch.int32), None)

    gen._stage_arena = stage_arena
    gen._upload_arena = lambda *a: None
    gen._staging = lambda name, rows, width = None, dtype = torch.int32: torch.empty((rows, width), dtype = dtype)
    gen._sync_verify_pass = lambda device: None
    gen.on_queue_drained = lambda: None
    return gen


def draft_for(jobs, W):
    """Draft tokens matching every row's own sample, so a correctly aligned job accepts the whole window"""
    return torch.tensor([[TOKEN_BASE + job.row] * (W - 1) for job in jobs], dtype = torch.long)


def three_jobs(**failing_kw):
    filters = failing_kw.pop("filters", ())
    jobs = [
        StubJob("a", 0),
        StubJob("b", 1, filters = filters, **failing_kw),
        StubJob("c", 2),
    ]
    if failing_kw.get("fail_in") == "past_ids":
        # As with the real Job, only a sampler that asks for past IDs has them prepared
        jobs[1].sampler.reqs_past_ids = True
    return jobs


def run_round(gen, draft_tokens = None):
    results = []
    gen.iterate_gen(results, draft_tokens)
    return results


def check_contained(gen, jobs, results, failing, W = 1, error_cls = Injected):
    errors = [r for r in results if r["stage"] == "error"]
    assert [r["job"] for r in errors] == [failing]
    assert isinstance(errors[0]["error"], error_cls)
    assert errors[0]["eos"] is True and errors[0]["serial"] == failing.serial_number
    assert failing.deallocated and not failing.committed
    assert failing not in gen.active_jobs
    for job in jobs:
        if job is failing: continue
        assert job in gen.active_jobs
        assert not job.deallocated
        # Each surviving job read only its own row, and accepted the whole draft window
        assert set(job.rows_seen) == {job.row}
        assert job.tokens == [TOKEN_BASE + job.row] * W
        assert job.accepted_draft_tokens == W - 1
        assert job.rejected_draft_tokens == 0
    # The generator is still usable: the next round runs the survivors only
    before = {job.identifier: len(job.tokens) for job in gen.active_jobs}
    more = run_round(gen, draft_for(gen.active_jobs, W) if W > 1 else None)
    assert not [r for r in more if r["stage"] == "error"]
    assert gen.forward_rows[-1] == len(jobs) - 1
    for job in gen.active_jobs:
        assert len(job.tokens) == before[job.identifier] + W


FAILURES = {
    "sampler": dict(fail_in = "receive_logits"),
    "stop_string_step": dict(fail_in = "receive_sample"),
    "past_ids": dict(fail_in = "past_ids"),
    "filter_sync": dict(filters = (StubFilter(False, 1, Injected("sync filter")),)),
    "filter_bg": dict(filters = (StubFilter(True, 1, Injected("background filter")),)),
}


@pytest.mark.parametrize("kind", list(FAILURES))
def test_single_token(kind, monkeypatch):
    kw = dict(FAILURES[kind])
    if "filters" in kw:
        kw["filters"] = tuple(StubFilter(f.background, f.fail_at, f.error) for f in kw["filters"])
    jobs = three_jobs(**kw)
    gen = make_generator(jobs, monkeypatch)
    results = run_round(gen)
    check_contained(gen, jobs, results, jobs[1])


@pytest.mark.parametrize("serial", [False, True], ids = ["batched_readback", "serial_walk"])
@pytest.mark.parametrize("kind", list(FAILURES))
def test_speculative_first_position(kind, serial, monkeypatch):
    W = 4
    monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", serial)
    kw = dict(FAILURES[kind])
    if "filters" in kw:
        kw["filters"] = tuple(StubFilter(f.background, f.fail_at, f.error) for f in kw["filters"])
    jobs = three_jobs(**kw)
    gen = make_generator(jobs, monkeypatch, W)
    results = run_round(gen, draft_for(jobs, W))
    check_contained(gen, jobs, results, jobs[1], W)


@pytest.mark.parametrize("serial", [False, True], ids = ["batched_readback", "serial_walk"])
@pytest.mark.parametrize("kind", ["sampler", "stop_string_step", "past_ids", "filter_sync", "filter_bg"])
def test_speculative_mid_window(kind, serial, monkeypatch):
    # The failure comes at the third position of the window, after two draft tokens were accepted (and, with
    # filters, after the filters advanced inside the window)
    W = 4
    monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", serial)
    if kind == "sampler":
        kw = dict(fail_in = "receive_logits", fail_at = 3)
    elif kind == "stop_string_step":
        kw = dict(fail_in = "receive_sample", fail_at = 3)
    elif kind == "past_ids":
        # Past IDs force the serial walk; call 1 is the round's preparation, 2 and 3 follow accepted drafts
        kw = dict(fail_in = "past_ids", fail_at = 3)
    else:
        kw = dict(filters = (StubFilter(kind == "filter_bg", 3, Injected(kind)),))
    jobs = three_jobs(**kw)
    gen = make_generator(jobs, monkeypatch, W)
    results = run_round(gen, draft_for(jobs, W))
    check_contained(gen, jobs, results, jobs[1], W)
    # The failing job's partial window was not counted as a completed round
    assert jobs[1].draft_stats == []


def test_two_failures_one_round(monkeypatch):
    jobs = [
        StubJob("a", 0, fail_in = "receive_logits"),
        StubJob("b", 1),
        StubJob("c", 2, filters = (StubFilter(False, 1, Injected("sync")),)),
    ]
    gen = make_generator(jobs, monkeypatch, 3)
    results = run_round(gen, draft_for(jobs, 3))
    errors = [r["job"] for r in results if r["stage"] == "error"]
    assert sorted(errors, key = lambda job: job.row) == [jobs[0], jobs[2]]
    assert gen.active_jobs == [jobs[1]]
    assert jobs[0].deallocated and jobs[2].deallocated and not jobs[1].deallocated
    assert not jobs[0].committed and not jobs[2].committed
    # The survivor between two failed rows read only its own row at every position
    assert jobs[1].rows_seen == [1] * 3
    assert jobs[1].tokens == [TOKEN_BASE + 1] * 3
    assert jobs[1].accepted_draft_tokens == 2 and jobs[1].rejected_draft_tokens == 0


@pytest.mark.parametrize("error", [
    RuntimeError("HIP error: an illegal memory access was encountered"),
    RuntimeError("CUDA error: device-side assert triggered"),
    NonFiniteLogits("Job 'b' produced non-finite logits"),
    KeyboardInterrupt(),
], ids = ["hip", "cuda", "nonfinite", "keyboard_interrupt"])
@pytest.mark.parametrize("W, serial", [(1, False), (4, False), (4, True)],
                         ids = ["single", "speculative_batched", "speculative_serial"])
def test_fatal_errors_escape(error, W, serial, monkeypatch):
    monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", serial)
    jobs = three_jobs(fail_in = "receive_logits", error = error)
    gen = make_generator(jobs, monkeypatch, W)
    with pytest.raises(type(error)) as caught:
        run_round(gen, draft_for(jobs, W) if W > 1 else None)
    assert caught.value is error
    assert not any(job.deallocated for job in jobs)
    assert jobs[1] in gen.active_jobs


def test_fatal_filter_error_escapes(monkeypatch):
    error = RuntimeError("hipErrorLaunchFailure")
    jobs = three_jobs(filters = (StubFilter(True, 1, error),))
    gen = make_generator(jobs, monkeypatch)
    with pytest.raises(RuntimeError) as caught:
        run_round(gen)
    assert caught.value is error
    assert not any(job.deallocated for job in jobs)
    assert jobs[1] in gen.active_jobs
