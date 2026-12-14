"""
Per-job containment for filter activation (attach/reset before page allocation) and
background-worker selection (use_background_worker) in Generator (AUD-25, reusing L-020).
No GPU or model needed.
"""
import asyncio
import os
import sys
import threading
import time
from types import SimpleNamespace

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (_TESTS_DIR, os.path.dirname(_TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pytest
import torch

import exllamav3.generator.generator as gen_mod
from exllamav3.cache.cache import Cache
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.async_generator import AsyncGenerator, AsyncJob
from exllamav3.generator.filter import Filter
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job, NonFiniteLogits
from exllamav3.modules.gated_delta_net import GDNState

import test_sampling_containment_cpu_ as sampling_helpers
from test_sampling_containment_cpu_ import (
    Injected,
    StubFilter,
    StubJob,
    check_contained,
    draft_for,
    make_generator,
    run_round,
)

pytestmark = pytest.mark.nogpu


@pytest.fixture(autouse = True)
def _close_stub_filter_pools():
    """Shut down every stub generator's filter pool created via sampling_helpers."""
    yield
    while sampling_helpers._pools:
        sampling_helpers._pools.pop().shutdown(wait = True)


def _make_cache(recurrent: bool = False, pages: int = 8, num_slots: int = 2) -> Cache:
    c = object.__new__(Cache)
    c.model = SimpleNamespace(
        caps = {"recurrent_states": recurrent},
        config = SimpleNamespace(vocab_size = 100, infer_params = SimpleNamespace()),
        output_device = "cpu",
        loaded_tp = False,
    )
    c.max_num_tokens = PAGE_SIZE * pages
    c.num_slots = num_slots
    c.recurrent_layers = {}
    c.recurrent_state_cls = GDNState
    c.initialized = True
    c.max_history = 4
    c.num_layers = 0
    c.layers = {}
    return c


class ActivationProbeFilter(Filter):
    def __init__(self, mode: str, error: BaseException | None = None):
        super().__init__(None, None, None, False)
        self.mode = mode
        self.error = error

    def attach(self, job):
        if self.mode == "attach":
            raise self.error if self.error is not None else ValueError("attach")
        super().attach(job)

    def reset(self):
        if self.mode == "reset":
            raise self.error if self.error is not None else ValueError("reset")

    def use_background_worker(self):
        if self.mode == "worker":
            raise self.error if self.error is not None else ValueError("worker")
        return False

    def get_next_logit_mask(self):
        return torch.zeros((1, self.vocab_size), dtype = torch.half)

    def accept_token(self, token):
        pass

    def is_completed(self):
        return False


class WorkerFaultFilter(StubFilter):
    """StubFilter whose use_background_worker() raises on the fail_at-th call."""

    def __init__(
        self,
        background: bool = True,
        fail_at: int = 1,
        error: BaseException | None = None,
        wait_for: threading.Event | None = None,
    ):
        super().__init__(background = background)
        self.worker_calls = 0
        self.worker_fail_at = fail_at
        self.worker_error = error if error is not None else Injected("worker")
        self.wait_for = wait_for

    def use_background_worker(self):
        self.worker_calls += 1
        if self.worker_calls == self.worker_fail_at:
            if self.wait_for is not None:
                assert self.wait_for.wait(timeout = 2.0)
            raise self.worker_error
        return self.background


class TrackedBgFilter(StubFilter):
    """Background filter that signals when its worker starts and records completion."""

    def __init__(self, started_evt: threading.Event | None = None, delay: float = 0.02):
        super().__init__(background = True)
        self.started_evt = started_evt
        self.delay = delay
        self.finished = False

    def get_next_logit_mask(self):
        if self.started_evt is not None:
            self.started_evt.set()
        if self.delay:
            time.sleep(self.delay)
        self.finished = True
        return super().get_next_logit_mask()


class WaitingSyncFaultFilter(StubFilter):
    """Synchronous filter that waits for a sibling bg future to start, then raises."""

    def __init__(self, started_evt: threading.Event, error: BaseException | None = None):
        super().__init__(background = False, fail_at = 1, error = error or Injected("sync"))
        self.started_evt = started_evt

    def get_next_logit_mask(self):
        assert self.started_evt.wait(timeout = 2.0)
        return super().get_next_logit_mask()


class DeterministicSampler:
    reqs_past_ids = False

    def __init__(self, tag: int, token: int):
        self.tag = tag
        self.token = token

    def forward(self, logits, past, seed, tok, logit_mask):
        assert int(logits[0, 0, 0].item()) == self.tag
        return torch.tensor([[self.token]], dtype = torch.long)


@pytest.mark.parametrize("recurrent", [False, True], ids = ["kv", "recurrent"])
@pytest.mark.parametrize("reverse", [False, True], ids = ["good_first", "fail_first"])
@pytest.mark.parametrize("mode", ["ok", "attach", "reset"])
def test_async_filter_activation_failure(mode, reverse, recurrent):
    async def run():
        c = _make_cache(recurrent = recurrent)
        ag = AsyncGenerator(
            c.model, c, None, max_batch_size = 2, enable_defrag = False, pipelined_prefill = False
        )
        g = ag.generator
        g.model.prefill = lambda **kw: None

        def finish(out, *args, **kw):
            for j in list(g.active_jobs):
                if not j.is_prefill_done():
                    continue
                j.deallocate_pages()
                g.active_jobs.remove(j)
                out.append({"job": j, "stage": "streaming", "eos": True, "serial": j.serial_number})

        g.iterate_gen = finish
        alloc_called = []

        def req(with_probe):
            aj = AsyncJob(
                ag,
                input_ids = torch.ones((1, 8), dtype = torch.long),
                max_new_tokens = 2,
                filters = [ActivationProbeFilter(mode)] if with_probe else [],
            )
            if with_probe:
                orig_alloc = aj.job.allocate_pages

                def tracked_alloc():
                    alloc_called.append(True)
                    return orig_alloc()

                aj.job.allocate_pages = tracked_alloc
            return aj

        async def consume(aj):
            try:
                events = [ev async for ev in aj]
                assert events[-1]["eos"]
                return "ok"
            except ValueError as e:
                return str(e)

        try:
            first = [req(reverse), req(not reverse)]
            ab = await asyncio.wait_for(asyncio.gather(*(consume(q) for q in first)), 3)
            follow = await asyncio.wait_for(consume(req(False)), 3)
            expected = ["ok", "ok"] if mode == "ok" else ([mode, "ok"] if reverse else ["ok", mode])
            assert ab == expected
            assert follow == "ok"
            assert ag.error is None
            assert g.num_active_jobs() == 0
            assert g.num_pending_jobs() == 0
            assert len(g.pagetable.referenced_pages) == 0
            if recurrent:
                assert sorted(c.free_list) == [0, 1]
            if mode != "ok":
                assert not alloc_called
        finally:
            g.clear_queue()
            await ag.close()

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["attach", "reset"])
def test_start_jobs_failed_activation_preserves_neighbor_and_skips(mode):
    c = _make_cache(recurrent = False, pages = 3)
    g = Generator(c.model, c, None, max_batch_size = 2, enable_defrag = False, pipelined_prefill = False)
    try:
        # Hold 1 page so 2 remain unreferenced; big (needs 3 pages) is skipped with max_skips = 1.
        # The failing job must not consume big's skip budget or prevent neighbor from starting.
        holder = Job(input_ids = torch.ones((1, 8), dtype = torch.long), max_new_tokens = 2)
        g.enqueue(holder)
        start_holder = []
        g.iterate_start_jobs(start_holder)
        assert [r["stage"] for r in start_holder] == ["started"]

        big = Job(
            input_ids = torch.ones((1, PAGE_SIZE * 2 + 10), dtype = torch.long),
            max_new_tokens = 2,
            max_skips = 1,
        )
        failing = Job(
            input_ids = torch.ones((1, 8), dtype = torch.long),
            max_new_tokens = 2,
            filters = [ActivationProbeFilter(mode)],
        )
        neighbor = Job(input_ids = torch.ones((1, 8), dtype = torch.long), max_new_tokens = 2)
        g.enqueue([big, failing, neighbor])

        results = []
        g.iterate_start_jobs(results)

        errors = [r for r in results if r["stage"] == "error"]
        started = [r for r in results if r["stage"] == "started"]
        assert [r["job"] for r in errors] == [failing]
        assert isinstance(errors[0]["error"], ValueError) and str(errors[0]["error"]) == mode
        assert errors[0]["eos"] is True and errors[0]["serial"] == failing.serial_number
        assert [r["job"] for r in started] == [neighbor]
        assert failing not in g.active_jobs and failing not in g.pending_jobs
        assert neighbor in g.active_jobs
        assert big in g.pending_jobs and big.skips == 1
        assert len(g.pagetable.referenced_pages) == 2
    finally:
        g.clear_queue()
        g.close()


@pytest.mark.parametrize("mode", ["attach", "reset"])
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("HIP error: an illegal memory access was encountered"),
        RuntimeError("CUDA error: device-side assert triggered"),
        KeyboardInterrupt(),
        asyncio.CancelledError(),
    ],
    ids = ["hip", "cuda", "keyboard_interrupt", "cancelled"],
)
def test_start_jobs_fatal_activation_escapes(mode, error):
    c = _make_cache(recurrent = False)
    g = Generator(c.model, c, None, max_batch_size = 2, enable_defrag = False, pipelined_prefill = False)
    try:
        job = Job(
            input_ids = torch.ones((1, 8), dtype = torch.long),
            max_new_tokens = 2,
            filters = [ActivationProbeFilter(mode, error = error)],
        )
        g.enqueue(job)
        results = []
        with pytest.raises(type(error)) as caught:
            g.iterate_start_jobs(results)
        assert caught.value is error
        assert job not in g.active_jobs
        assert len(g.pagetable.referenced_pages) == 0
        assert results == []
    finally:
        g.clear_queue()
        g.close()


@pytest.mark.parametrize("failing_idx", [0, 1, 2], ids = ["first", "middle", "last"])
@pytest.mark.parametrize(
    "W, serial",
    [(1, False), (4, False), (4, True)],
    ids = ["single", "speculative_batched", "speculative_serial"],
)
def test_use_background_worker_failure_contained_and_overlap_kept(failing_idx, W, serial, monkeypatch):
    monkeypatch.setattr(gen_mod, "_NO_BATCH_READBACK", serial)
    jobs = []
    bg_neighbors = []
    for row, name in enumerate(("a", "b", "c")):
        if row == failing_idx:
            filters = (WorkerFaultFilter(background = True, fail_at = 1),)
        elif row == (failing_idx + 1) % 3:
            filters = (StubFilter(background = True),)
        else:
            filters = (StubFilter(background = False),)
        job = StubJob(name, row, filters = filters)
        jobs.append(job)
        if row != failing_idx and filters[0].background:
            bg_neighbors.append(job)

    gen = make_generator(jobs, monkeypatch, W)
    orig_forward = gen.model.forward
    overlap_seen = []

    def check_overlap_forward(input_ids, params):
        overlap_seen.append([len(j.filter_futures) for j in bg_neighbors])
        return orig_forward(input_ids, params)

    gen.model.forward = check_overlap_forward

    results = run_round(gen, draft_for(jobs, W) if W > 1 else None)
    # Surviving background filter was launched before model.forward() for overlap
    assert overlap_seen[0] == [1] * len(bg_neighbors)
    assert jobs[failing_idx].filter_futures == []
    assert jobs[failing_idx].logit_masks == []
    check_contained(gen, jobs, results, jobs[failing_idx], W)
    # Normal follow-up round still launches background filters before forward()
    assert overlap_seen[1] == [1] * len(bg_neighbors)


@pytest.mark.parametrize(
    "W, fail_at",
    [(1, 2), (1, 3), (4, 4)],
    ids = ["site2_after_forward", "prepare_logit_mask", "speculative_mid_window"],
)
def test_use_background_worker_failure_later_calls(W, fail_at, monkeypatch):
    jobs = [
        StubJob("a", 0, filters = (StubFilter(background = True),)),
        StubJob("b", 1, filters = (WorkerFaultFilter(background = True, fail_at = fail_at),)),
        StubJob("c", 2, filters = (StubFilter(background = False),)),
    ]
    gen = make_generator(jobs, monkeypatch, W)
    results = run_round(gen, draft_for(jobs, W) if W > 1 else None)
    assert jobs[1].filter_futures == []
    assert jobs[1].logit_masks == []
    check_contained(gen, jobs, results, jobs[1], W)


@pytest.mark.parametrize("where", ["worker_site1", "sync_site2", "bg_mask"])
def test_pending_futures_drained_on_filter_failure(where, monkeypatch):
    started = threading.Event()
    if where == "worker_site1":
        tracked = TrackedBgFilter(started_evt = started)
        filters = (tracked, WorkerFaultFilter(background = True, fail_at = 1, wait_for = started))
    elif where == "sync_site2":
        tracked = TrackedBgFilter(started_evt = started)
        filters = (tracked, WaitingSyncFaultFilter(started_evt = started))
    else:
        tracked = TrackedBgFilter(delay = 0.02)
        filters = (StubFilter(True, 1, Injected("bg_mask")), tracked)

    jobs = [
        StubJob("a", 0, filters = (StubFilter(background = True),)),
        StubJob("b", 1, filters = filters),
        StubJob("c", 2, filters = (StubFilter(background = False),)),
    ]
    gen = make_generator(jobs, monkeypatch)
    submitted = []
    orig_submit = gen.filter_pool.submit

    def spy_submit(fn, *a, **kw):
        fut = orig_submit(fn, *a, **kw)
        submitted.append(fut)
        return fut

    monkeypatch.setattr(gen.filter_pool, "submit", spy_submit)
    results = run_round(gen)

    assert jobs[1].filter_futures == []
    assert jobs[1].logit_masks == []
    assert all(fut.done() for fut in submitted)
    if where in ("worker_site1", "sync_site2"):
        assert tracked.finished
    check_contained(gen, jobs, results, jobs[1])


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("HIP error: an illegal memory access was encountered"),
        RuntimeError("CUDA error: device-side assert triggered"),
        NonFiniteLogits("Job 'b' produced non-finite logits"),
        KeyboardInterrupt(),
    ],
    ids = ["hip", "cuda", "nonfinite", "keyboard_interrupt"],
)
def test_use_background_worker_fatal_escapes_and_drains(error, monkeypatch):
    started = threading.Event()
    tracked = TrackedBgFilter(started_evt = started)
    jobs = [
        StubJob("a", 0, filters = (StubFilter(background = True),)),
        StubJob("b", 1, filters = (tracked, WorkerFaultFilter(error = error, wait_for = started))),
        StubJob("c", 2, filters = (StubFilter(background = False),)),
    ]
    gen = make_generator(jobs, monkeypatch)
    submitted = []
    orig_submit = gen.filter_pool.submit

    def spy_submit(fn, *a, **kw):
        fut = orig_submit(fn, *a, **kw)
        submitted.append(fut)
        return fut

    monkeypatch.setattr(gen.filter_pool, "submit", spy_submit)
    with pytest.raises(type(error)) as caught:
        run_round(gen)

    assert caught.value is error
    assert tracked.finished
    assert all(fut.done() for fut in submitted)
    assert all(job.filter_futures == [] and job.logit_masks == [] for job in jobs)
    assert not any(job.deallocated for job in jobs)
    assert jobs[1] in gen.active_jobs


@pytest.mark.parametrize("reverse", [False, True], ids = ["fail_first", "good_first"])
def test_use_background_worker_real_pages_and_recurrent_rollback(reverse, monkeypatch):
    monkeypatch.setattr(gen_mod, "cuda_sync_active", lambda: None)
    monkeypatch.setattr(
        Job,
        "get_pinned_logit_mask",
        lambda self: torch.empty((1, self.generator.padded_vocab_size), dtype = torch.half),
    )

    c = _make_cache(recurrent = True, pages = 8, num_slots = 2)
    g = Generator(
        c.model,
        c,
        None,
        max_batch_size = 2,
        max_chunk_size = 256,
        recurrent_checkpoint_interval = 256,
        enable_defrag = False,
        pipelined_prefill = False,
    )
    pieces = [chr(64 + i) for i in range(128)]
    g.tokenizer = SimpleNamespace(get_id_to_piece_list = lambda *_: pieces)
    g.sample_pinned = torch.empty((32, 1), dtype = torch.long)
    g.draft_sample_pinned = torch.empty((32, 8), dtype = torch.long)

    def cpu_stage_arena(rows, width, with_positions):
        n = rows * width + rows * (2 if with_positions else 1)
        host = torch.zeros((n,), dtype = torch.int32)
        return host, g._arena_views(host, rows, width, with_positions), {}

    g._stage_arena = cpu_stage_arena
    g._upload_arena = lambda *a: None
    g._staging = lambda name, rows, width = None, dtype = torch.int32: torch.zeros(
        (rows,) if width is None else (rows, width), dtype = dtype
    )
    g._sync_verify_pass = lambda device: None
    g.model.prefetch_tokens = lambda tokens: None

    def prefill(input_ids, params):
        states = params.get("recurrent_states")
        if states:
            for state in states:
                state.position += input_ids.shape[1]

    def forward(input_ids, params):
        n = input_ids.shape[1]
        logits = torch.zeros((*input_ids.shape, 128))
        for row, state in enumerate(params["recurrent_states"]):
            job = next(
                j for j in g.active_jobs if j.recurrent_state is not None and j.recurrent_state.target is state
            )
            state.position += n
            state.last_history = n if params.get("recurrent_history") else 0
            logits[row, :, 0] = job.identifier
        return logits

    g.model.prefill = prefill
    g.model.forward = forward

    try:
        failing = Job(
            input_ids = torch.full((1, PAGE_SIZE - 1), 61, dtype = torch.long),
            max_new_tokens = 4,
            identifier = 1,
            stop_conditions = [],
            filters = [ActivationProbeFilter("worker")],
            sampler = DeterministicSampler(1, 5),
        )
        healthy = Job(
            input_ids = torch.full((1, 12), 75, dtype = torch.long),
            max_new_tokens = 4,
            identifier = 15,
            stop_conditions = [],
            filters = [ActivationProbeFilter("ok")],
            sampler = DeterministicSampler(15, 7),
        )
        g.enqueue([healthy, failing] if reverse else [failing, healthy])

        out = []
        g.iterate_start_jobs(out)
        failing_pages = list(failing.sequences[0].allocated_pages)
        assert len(failing_pages) == 2

        # Complete prefill for both jobs before running a speculative verify round that crosses PAGE_SIZE
        for j in list(g.active_jobs):
            j.prefill(out)
        assert failing.is_prefill_done() and healthy.is_prefill_done()
        assert failing_pages[0].kv_position == PAGE_SIZE - 2
        assert failing_pages[1].kv_position == 0

        # Draft window of 2 writes across page 0 -> page 1 before use_background_worker() raises
        draft = torch.full((2, 2), 7, dtype = torch.long)
        g.iterate_gen(out, draft)

        errors = [r for r in out if r["stage"] == "error"]
        assert [r["job"] for r in errors] == [failing]
        assert isinstance(errors[0]["error"], ValueError) and str(errors[0]["error"]) == "worker"
        assert failing not in g.active_jobs
        assert failing_pages[0].kv_position == PAGE_SIZE - 2
        assert failing_pages[1].kv_position == 0

        # Drain remaining tokens for healthy neighbor via regular iterate()
        for _ in range(10):
            if not g.num_remaining_jobs():
                break
            out.extend(g.iterate())
        assert not g.num_remaining_jobs()
        assert len(g.pagetable.referenced_pages) == 0
        assert sorted(c.free_list) == [0, 1]

        healthy_eos = [r for r in out if r["job"] is healthy and r.get("eos")]
        assert len(healthy_eos) == 1 and healthy_eos[0]["new_tokens"] == 4
        assert healthy_eos[0]["full_completion"] == pieces[7] * 4

        # Follow-up job runs cleanly after the failure
        follow = Job(
            input_ids = torch.full((1, 10), 80, dtype = torch.long),
            max_new_tokens = 2,
            identifier = 20,
            stop_conditions = [],
            sampler = DeterministicSampler(20, 9),
        )
        g.enqueue(follow)
        follow_out = []
        for _ in range(10):
            if not g.num_remaining_jobs():
                break
            follow_out.extend(g.iterate())
        follow_eos = [r for r in follow_out if r["job"] is follow and r.get("eos")]
        assert len(follow_eos) == 1 and follow_eos[0]["full_completion"] == pieces[9] * 2
        assert len(g.pagetable.referenced_pages) == 0
        assert sorted(c.free_list) == [0, 1]
    finally:
        g.clear_queue()
        g.close()
