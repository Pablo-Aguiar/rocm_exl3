"""
CPU regression tests for cache slot ownership across generator replacement (AUD-17),
failed constructor non-interference (AUD-18), and prefill chunk size floor (AUD-20).

No GPU or model weights needed: uses real Cache, Generator, AsyncGenerator, Job and
GDNState-like stub recurrent states on CPU.
"""

from __future__ import annotations

import asyncio
from collections import deque
from types import SimpleNamespace

import pytest
import torch

from exllamav3.cache.cache import Cache
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.async_generator import AsyncGenerator, AsyncJob, _CANCELLED_SENTINEL
from exllamav3.generator.generator import Generator
from exllamav3.generator.job import Job

pytestmark = pytest.mark.nogpu


class _StubState:
    def __init__(self, cache, slot: int, position: int = 0, clear: bool = True, **kwargs):
        self.cache = cache
        self.slot = slot
        self.position = position
        self.last_history = 0
        self.checkpoint_size = 0

    def free(self):
        self.cache.release_state(self)

    def reset(self):
        self.position = 0
        self.last_history = 0

    def stash(self):
        return {"position": self.position, "checkpoint_size": 0}


def _make_cache(num_slots: int = 2, max_pages: int = 8, max_history: int = 4, recurrent: bool = True):
    c = object.__new__(Cache)
    c.model = SimpleNamespace(
        caps = {"recurrent_states": recurrent},
        config = SimpleNamespace(vocab_size = 100, infer_params = SimpleNamespace()),
        output_device = "cpu",
        loaded_tp = False,
    )
    c.max_num_tokens = PAGE_SIZE * max_pages
    c.num_slots = num_slots
    c.max_history = max_history
    c._state_generation = 0
    c.free_list = deque(range(num_slots))
    c.recurrent_layers = {}
    c.recurrent_state_cls = _StubState
    c.initialized = True
    c.num_layers = 0
    c.layers = {}
    return c


def _make_gen(cache, **kw):
    return Generator(
        cache.model,
        cache,
        None,
        max_batch_size = cache.num_slots,
        enable_defrag = False,
        pipelined_prefill = False,
        **kw,
    )


def _start_job(gen, prompt_len: int = 4) -> Job:
    job = Job(input_ids = torch.ones((1, prompt_len), dtype = torch.long), max_new_tokens = 4)
    gen.enqueue(job)
    out = []
    gen.iterate_start_jobs(out)
    assert job in gen.active_jobs
    return job


def test_late_cancel_and_clear_queue_after_replacement_keep_slots_unique():
    # AUD-17: old Generator closes or is superseded while holding slot 0; a replacement Generator
    # starts two jobs on the same Cache. Late cancel / clear_queue / direct state.free() on the old
    # owner must never return slot 0 to the new owner's free_list.
    cache = _make_cache(num_slots = 2)
    gen1 = _make_gen(cache)
    old_job = _start_job(gen1)
    old_state = old_job.recurrent_state
    assert old_state.target.slot == 0
    assert list(cache.free_list) == [1]

    # Replacement generator takes over the cache without closing gen1 first
    gen2 = _make_gen(cache)
    assert list(cache.free_list) == [0, 1]
    j_a = _start_job(gen2)
    assert j_a.recurrent_state.target.slot == 0
    assert list(cache.free_list) == [1]

    # Superseded gen1 attempts cancel, clear_queue, and direct old_state.free()
    gen1.cancel(old_job)
    gen1.clear_queue()
    old_state.free()
    old_state.free()
    assert list(cache.free_list) == [1]

    # Starting a second job on gen2 must receive slot 1 (unique from j_a's slot 0)
    j_b = _start_job(gen2)
    assert j_b.recurrent_state.target.slot == 1
    assert j_a.recurrent_state.target.slot != j_b.recurrent_state.target.slot
    assert list(cache.free_list) == []

    # Draining gen2 restores exactly the 2 unique slots (never 3!)
    gen2.cancel(j_a)
    gen2.cancel(j_b)
    assert sorted(cache.free_list) == [0, 1]
    assert len(cache.free_list) == 2

    # Superseded gen1 refuses new work and iterate(), and close() does not touch gen2
    with pytest.raises(RuntimeError, match = "no longer owns"):
        gen1.enqueue(Job(input_ids = torch.ones((1, 4), dtype = torch.long), max_new_tokens = 2))
    with pytest.raises(RuntimeError, match = "no longer owns"):
        gen1.iterate()
    gen1.close()
    gen2.close()


def test_double_release_of_current_state_is_idempotent():
    cache = _make_cache(num_slots = 2)
    s0 = cache.get_new_state()
    assert s0.slot == 0 and list(cache.free_list) == [1]
    s0.free()
    s0.free()
    cache.release_state(s0)
    assert sorted(cache.free_list) == [0, 1]
    assert len(cache.free_list) == 2


def test_async_late_cancel_after_close_preserves_new_owner_and_wakes_consumer():
    # AUD-17 + AUD-14: after AsyncGenerator.close() and replacement on the same Cache, a late
    # await old_async_job.cancel() must not duplicate slots and must leave consumers unblocked.
    async def run():
        cache = _make_cache(num_slots = 2)
        ag1 = AsyncGenerator(
            cache.model, cache, None,
            max_batch_size = 2, enable_defrag = False, pipelined_prefill = False,
        )
        # Keep the background loop from running forward() on the stub model
        ag1.iteration_task.cancel()
        try:
            await ag1.iteration_task
        except asyncio.CancelledError:
            pass

        aj1 = AsyncJob(ag1, input_ids = torch.ones((1, 4), dtype = torch.long), max_new_tokens = 4)
        ag1.generator.iterate_start_jobs([])
        old_state = aj1.job.recurrent_state
        assert old_state.target.slot == 0

        await ag1.close()
        # Consumer parked on aj1.queue received the cancel sentinel (AUD-14)
        assert aj1.queue.get_nowait() is _CANCELLED_SENTINEL

        # Replacement generator allocates slot 0
        gen2 = _make_gen(cache)
        j_new = _start_job(gen2)
        assert j_new.recurrent_state.target.slot == 0
        assert list(cache.free_list) == [1]

        # Late cancel from old AsyncJob must be a safe no-op on the shared cache
        await aj1.cancel()
        assert list(cache.free_list) == [1]

        j_new2 = _start_job(gen2)
        assert j_new2.recurrent_state.target.slot == 1
        assert list(cache.free_list) == []

        gen2.cancel(j_new)
        gen2.cancel(j_new2)
        assert sorted(cache.free_list) == [0, 1] and len(cache.free_list) == 2
        gen2.close()

    asyncio.run(run())


def test_async_fatal_error_then_late_cancel_keeps_slots_consistent():
    async def run():
        cache = _make_cache(num_slots = 2)
        ag1 = AsyncGenerator(
            cache.model, cache, None,
            max_batch_size = 2, enable_defrag = False, pipelined_prefill = False,
        )
        ag1.iteration_task.cancel()
        try:
            await ag1.iteration_task
        except asyncio.CancelledError:
            pass

        aj1 = AsyncJob(ag1, input_ids = torch.ones((1, 4), dtype = torch.long), max_new_tokens = 4)
        ag1.generator.iterate_start_jobs([])
        ag1.error = RuntimeError("fatal device error")
        await ag1.close()

        gen2 = _make_gen(cache)
        j2 = _start_job(gen2)
        assert j2.recurrent_state.target.slot == 0
        await aj1.cancel()
        assert list(cache.free_list) == [1]
        gen2.cancel(j2)
        assert sorted(cache.free_list) == [0, 1]
        gen2.close()

    asyncio.run(run())


def test_failed_constructor_does_not_invalidate_existing_owner():
    # AUD-18 + AUD-20: invalid constructor arguments must raise BEFORE bumping cache.owner_serial,
    # resetting state slots, or closing the existing owner's pipeline.
    cache = _make_cache(num_slots = 2, max_history = 2)
    gen1 = _make_gen(cache)
    j1 = _start_job(gen1)
    serial_before = cache.owner_serial
    gen_before = cache._state_generation
    sentinel_pipeline = SimpleNamespace(closed = False, close = lambda: None)
    cache.model.pipeline = sentinel_pipeline

    # Negative num_draft_tokens
    with pytest.raises(ValueError, match = "num_draft_tokens"):
        _make_gen(cache, num_draft_tokens = -1)
    # Chunk size below one page (AUD-20)
    for bad_chunk in (-1, 0, 1, PAGE_SIZE - 1):
        with pytest.raises(ValueError, match = "max_chunk_size"):
            _make_gen(cache, max_chunk_size = bad_chunk)
    # Recurrent history too short for requested draft tokens
    with pytest.raises(ValueError, match = "max_history"):
        _make_gen(cache, ngram_match_min = 2, num_draft_tokens = 4)
    # disk_cache_dir without cpu_cache_size
    with pytest.raises(ValueError, match = "disk_cache_dir"):
        _make_gen(cache, disk_cache_dir = "/tmp/unused", cpu_cache_size = 0)
    # Misaligned checkpoint interval
    with pytest.raises(AssertionError, match = "checkpoint interval"):
        _make_gen(cache, recurrent_checkpoint_interval = 100)

    # Previous generator still owns the cache, its slot, and its pipeline
    assert cache.owner_serial == serial_before
    assert cache._state_generation == gen_before
    assert gen1._owns_cache()
    assert list(cache.free_list) == [1]
    assert cache.model.pipeline is sentinel_pipeline
    gen1.cancel(j1)
    assert sorted(cache.free_list) == [0, 1]
    cache.model.pipeline = None
    gen1.close()


def test_superseded_close_does_not_clear_new_owners_pipeline():
    cache = _make_cache(num_slots = 2)
    gen1 = _make_gen(cache)
    p1_closed = []
    gen1.pipeline = SimpleNamespace(close = lambda: p1_closed.append(True))
    cache.model.pipeline = gen1.pipeline

    gen2 = _make_gen(cache)
    p2 = SimpleNamespace(close = lambda: None)
    gen2.pipeline = p2
    cache.model.pipeline = p2

    gen1.close()
    # p1 was closed (by gen2 takeover and/or gen1.close) without touching gen2's pipeline
    assert p1_closed
    assert cache.model.pipeline is p2
    gen2.pipeline = None
    cache.model.pipeline = None
    gen2.close()


def test_closed_generator_refuses_enqueue_and_iterate():
    cache = _make_cache(num_slots = 2)
    gen = _make_gen(cache)
    gen.close()
    gen.close()  # idempotent
    with pytest.raises(RuntimeError, match = "closed"):
        gen.enqueue(Job(input_ids = torch.ones((1, 4), dtype = torch.long), max_new_tokens = 2))
    with pytest.raises(RuntimeError, match = "closed"):
        gen.iterate()


def test_draft_cache_ownership_guards_superseded_cancel(monkeypatch):
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory = False, **kw: orig_empty(*a, **kw))
    target_cache = _make_cache(num_slots = 2, recurrent = False)
    draft_cache = _make_cache(num_slots = 2, recurrent = True)
    draft_model = draft_cache.model
    draft_model.caps = {"recurrent_states": True, "default_draft_size": 2}
    gen1 = _make_gen(target_cache, draft_model = draft_model, draft_cache = draft_cache, num_draft_tokens = 2)
    assert gen1._owns_cache()

    # Another generator reuses draft_cache
    target_cache2 = _make_cache(num_slots = 2, recurrent = False)
    gen2 = _make_gen(target_cache2, draft_model = draft_model, draft_cache = draft_cache, num_draft_tokens = 2)
    assert not gen1._owns_cache()
    assert gen2._owns_cache()
    with pytest.raises(RuntimeError, match = "no longer owns"):
        gen1.iterate()
    gen1.close()
    gen2.close()


def test_superseded_generator_has_no_idle_work_and_skips_disk_flush():
    cache = _make_cache(num_slots = 2)
    gen1 = _make_gen(cache)
    flushed = []
    gen1.disk_page_cache = SimpleNamespace(write_disabled = False, close = lambda: None)
    gen1._disk_backlog = True
    gen1._flush_cache_to_disk_body = lambda **kw: flushed.append(kw) or {"pages": 1, "states": 0, "more": False}
    assert gen1.has_idle_work()

    # Superseded by gen2: has_idle_work(), idle_work() and flush_cache_to_disk() must not touch VRAM
    gen2 = _make_gen(cache)
    assert not gen1.has_idle_work()
    gen1.idle_work()
    res = gen1.flush_cache_to_disk()
    assert res == {"pages": 0, "states": 0, "more": False}
    assert flushed == []
    gen1.close()
    gen2.close()


def test_invalid_draft_confidence_and_aliased_draft_cache_preserve_owner(monkeypatch):
    orig_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda *a, pin_memory = False, **kw: orig_empty(*a, **kw))
    cache = _make_cache(num_slots = 2, recurrent = True)
    draft_cache = _make_cache(num_slots = 2, recurrent = False)
    draft_model = draft_cache.model
    draft_model.caps = {"recurrent_states": False, "default_draft_size": 2}
    gen1 = _make_gen(cache)
    j1 = _start_job(gen1)
    serial_before = cache.owner_serial
    gen_before = cache._state_generation

    with pytest.raises(AssertionError, match = "distinct"):
        _make_gen(cache, draft_model = draft_model, draft_cache = cache, num_draft_tokens = 2)
    with pytest.raises(AssertionError):
        _make_gen(
            cache, draft_model = draft_model, draft_cache = draft_cache,
            num_draft_tokens = 2, dynamic_draft_tokens = True, draft_confidence = 1.5,
        )

    assert cache.owner_serial == serial_before
    assert cache._state_generation == gen_before
    assert gen1._owns_cache()
    assert list(cache.free_list) == [1]
    gen1.cancel(j1)
    gen1.close()


def test_close_releases_all_resources_even_when_pipeline_close_raises():
    cache = _make_cache(num_slots = 2)
    gen = _make_gen(cache)
    closed = []
    gen.pipeline = SimpleNamespace(close = lambda: (_ for _ in ()).throw(RuntimeError("pipe boom")))
    cache.model.pipeline = gen.pipeline
    gen.disk_page_cache = SimpleNamespace(write_disabled = True, close = lambda: closed.append("disk"))
    gen.cpu_page_cache = SimpleNamespace(close = lambda: closed.append("cpu"))

    with pytest.raises(RuntimeError, match = "pipe boom"):
        gen.close()

    assert closed == ["disk", "cpu"]
    assert gen.filter_pool is None
    assert gen.pipeline is None and cache.model.pipeline is None
    # Subsequent close() is a clean no-op
    gen.close()


def test_close_flushes_inference_tensors_outside_inference_mode():
    # Regression (Astra P1-4): Generator.close() calls _flush_to_disk_inner() directly.
    # Without @torch.inference_mode() on _flush_to_disk_inner(), copying into inference-mode
    # CPU tier slots when close() runs outside inference_mode raises RuntimeError.
    cache = _make_cache(num_slots = 2)
    gen = _make_gen(cache)
    with torch.inference_mode():
        slot = torch.zeros(4, dtype = torch.float32)
    src = torch.ones(4, dtype = torch.float32)
    observed = {}

    def fake_flush_body(wait = False, max_pages = None):
        observed["inference_mode"] = torch.is_inference_mode_enabled()
        # Reproduces CPUPageCache slot.copy_(src) on a tensor allocated under inference_mode
        slot.copy_(src)
        return {"pages": 1, "states": 0, "more": False}

    closed = []
    gen.disk_page_cache = SimpleNamespace(write_disabled = False, close = lambda: closed.append("disk"))
    gen.disk_cache_flush_on_idle = True
    gen._flush_cache_to_disk_body = fake_flush_body
    gen.draft_sample_pinned = torch.zeros(4, dtype = torch.long)

    assert not torch.is_inference_mode_enabled()
    gen.close()
    assert observed["inference_mode"] is True
    assert torch.equal(slot, src)
    assert closed == ["disk"]
    assert gen.draft_sample_pinned is None


def test_aliased_draft_cache_without_draft_model_and_zero_checkpoint_intervals_rejected():
    # Regression (Astra P2-1 & P2-2): draft_cache=cache without draft_model must fail before
    # claiming ownership (not double-increment owner_serial), and zero/negative recurrent
    # checkpoint intervals must fail before claiming ownership (not cause ZeroDivisionError later).
    cache = _make_cache(num_slots = 2, recurrent = True)
    gen1 = _make_gen(cache)
    j1 = _start_job(gen1)
    serial_before = cache.owner_serial
    gen_before = cache._state_generation

    with pytest.raises(AssertionError, match = "distinct"):
        _make_gen(cache, draft_model = None, draft_cache = cache)
    with pytest.raises(AssertionError, match = "> 0"):
        _make_gen(cache, recurrent_checkpoint_interval = 0)
    with pytest.raises(AssertionError, match = "> 0"):
        _make_gen(cache, recurrent_checkpoint_interval = -256)
    with pytest.raises(AssertionError, match = "> 0"):
        _make_gen(cache, recurrent_checkpoint_interval_pp = 0)

    assert cache.owner_serial == serial_before
    assert cache._state_generation == gen_before
    assert gen1._owns_cache()
    assert list(cache.free_list) == [1]
    gen1.cancel(j1)
    gen1.close()
