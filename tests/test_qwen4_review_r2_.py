"""Regression tests for RowTable rank, staging-set and decode-prefetch ownership on failure/SIGINT paths,
host-memory lock rollback on interrupts, routing_std_logits per-expert operand sizes, ngram_hash_cpu output buffers,
and the dtype of an empty TableEmbedding decode."""

import ctypes
import signal
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.modules.embedding import TableEmbedding
from exllamav3.modules.row_table import MAX_PIN_SETS, RowTable

DEV = torch.device("cuda:0")


@pytest.fixture(scope="module", autouse=True)
def _inference_mode():
    with torch.inference_mode():
        yield


@pytest.mark.parametrize("stream_from_disk", [False, True])
def test_row_table_rejects_shards_that_are_not_2d(tmp_path, stream_from_disk):
    # Two (2, 65, 2) shards used to load as a (4, 65, 2) table with row_words = 65 (130 per row)
    key = "bad.table"
    save_file(
        {
            f"{key}.shard_0.trellis": torch.zeros((2, 65, 2), dtype=torch.int16),
            f"{key}.shard_1.trellis": torch.zeros((2, 65, 2), dtype=torch.int16),
        },
        str(tmp_path / "rank3.safetensors"),
    )
    stc = SafetensorsCollection(str(tmp_path))
    try:
        rt = RowTable.find(stc, key, "trellis")
        with pytest.raises(AssertionError, match="2D"):
            rt.open(stc, stream_from_disk=stream_from_disk)
    finally:
        stc.close()


def _ram_table(rows=8, words=4):
    rt = RowTable("t", ["t"])
    rt._set_stores([torch.arange(rows * words, dtype=torch.int16).view(rows, words)])
    return rt


def _resolve_in_order(ids, pin):
    return ids, True


def test_row_table_interrupted_submit_retires_its_staging_set():
    rt = _ram_table()

    class _Interrupted:
        def submit(self, *a, **k):
            # The real failure: the stage is already queued when the interrupt lands
            raise KeyboardInterrupt

    rt._executor = _Interrupted()
    acquired = []
    real_acquire = rt._take_pin
    rt._take_pin = lambda n: acquired.append(real_acquire(n)) or acquired[-1]
    ids = torch.tensor([1, 2, 3], dtype=torch.int64)
    with pytest.raises(KeyboardInterrupt):
        rt.prefetch(ids, 3, _resolve_in_order)
    assert rt._pending == [] and len(acquired) == 1
    # The set the interrupted stage may still write is out of the pool: never handed out again
    assert all(p is not acquired[0] for p in rt._pins)
    for _ in range(4):
        pin = real_acquire(3)
        assert pin is not acquired[0]
        pin.held = False


def test_row_table_interrupt_before_pending_entry_retires_its_staging_set():
    rt = _ram_table()

    class _InterruptOnce(list):
        def append(self, item):
            raise KeyboardInterrupt     # submit() returned, the entry never got queued

    rt._pending = _InterruptOnce()
    acquired = []
    real_acquire = rt._take_pin
    rt._take_pin = lambda n: acquired.append(real_acquire(n)) or acquired[-1]
    with pytest.raises(KeyboardInterrupt):
        rt.prefetch(torch.tensor([1, 2], dtype=torch.int64), 2, _resolve_in_order)
    rt._executor.shutdown(wait=True)
    rt._pending = []
    assert all(p is not acquired[0] for p in rt._pins)
    for _ in range(4):     # used to end in IndexError once every set was stuck held
        pin = real_acquire(2)
        assert pin is not acquired[0]
        pin.held = False


def test_defer_sigint_raises_after_the_block():
    from exllamav3.util.sigint import defer_sigint
    steps = []
    with pytest.raises(KeyboardInterrupt):
        with defer_sigint():
            signal.raise_signal(signal.SIGINT)
            steps.append("after signal")
    assert steps == ["after signal"]
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_row_table_sigint_while_acquiring_leaves_no_orphan_set():
    rt = _ram_table()
    real_acquire = rt._take_pin

    def acquire_then_sigint(n):
        pin = real_acquire(n)
        signal.raise_signal(signal.SIGINT)      # right after the set is marked held
        return pin

    rt._take_pin = acquire_then_sigint
    for k in range(2):
        with pytest.raises(KeyboardInterrupt):
            rt.prefetch(torch.tensor([1 + k, 2 + k], dtype=torch.int64), 2, _resolve_in_order)
    # Every held set belongs to a queued entry, so the pool can always make progress
    assert all(any(e["pin"] is p for e in rt._pending) for p in rt._pins if p.held)
    rt._take_pin = real_acquire
    for _ in range(3):      # used to end in IndexError with every set held and nothing pending
        rt._acquire_pin(2).held = False
        assert len(rt._pins) <= MAX_PIN_SETS
    rt.drain_prefetch()


def test_defer_sigint_replays_every_signal_to_a_custom_handler():
    from exllamav3.util.sigint import defer_sigint
    seen = []
    old = signal.signal(signal.SIGINT, lambda s, f: seen.append(s))
    try:
        with defer_sigint():
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
            assert seen == []
        assert seen == [signal.SIGINT, signal.SIGINT]
    finally:
        signal.signal(signal.SIGINT, old)


def test_defer_sigint_leaves_a_native_handler_alone(monkeypatch):
    from exllamav3.util import sigint
    monkeypatch.setattr(sigint.signal, "getsignal", lambda s: None)
    swapped = []
    monkeypatch.setattr(sigint.signal, "signal", lambda *a: swapped.append(a))
    with sigint.defer_sigint():
        pass
    assert swapped == []


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal disposition")
def test_defer_sigint_keeps_default_disposition_terminating():
    import subprocess
    code = ("import signal; from exllamav3.util.sigint import defer_sigint\n"
            "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
            "try:\n"
            "    with defer_sigint(): signal.raise_signal(signal.SIGINT)\n"
            "except KeyboardInterrupt: pass\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=__file__.rsplit("/tests/", 1)[0])
    assert r.returncode == -signal.SIGINT


def test_row_table_ctrl_c_while_waiting_for_a_set_is_not_deferred():
    rt = _ram_table()
    real_make_room = rt._make_room

    def make_room_then_sigint():
        real_make_room()
        signal.raise_signal(signal.SIGINT)      # stands in for a Ctrl+C during a slow retire
        raise AssertionError("the Ctrl+C should have been delivered at once")

    rt._make_room = make_room_then_sigint
    with pytest.raises(KeyboardInterrupt):
        rt.prefetch(torch.tensor([1, 2], dtype=torch.int64), 2, _resolve_in_order)
    assert rt._pending == [] and not any(p.held for p in rt._pins)


def test_row_table_failed_event_record_retires_its_staging_set(monkeypatch):
    rt = _ram_table()

    class _BrokenEvent:
        def record(self, stream=None):
            raise RuntimeError("event record failed")

    monkeypatch.setattr(torch.cuda, "Event", _BrokenEvent)

    def bad_decode(rows, pin, U):
        raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError, match="decode failed"):
        rt.lookup(torch.tensor([0, 5], dtype=torch.int64), 2, _resolve_in_order, bad_decode, DEV, synced=True)
    # No event guards the set's in-flight upload: it must not stay in the reusable pool
    assert rt._pins == [] and rt._pending == []


@pytest.mark.parametrize("synced", [False, True])
def test_row_table_failed_decode_records_upload_event(synced):
    rt = _ram_table()
    ids = torch.tensor([0, 5], dtype=torch.int64)

    def bad_decode(rows, pin, U):
        raise RuntimeError("decode failed")

    with pytest.raises(RuntimeError, match="decode failed"):
        rt.lookup(ids, 2, _resolve_in_order, bad_decode, DEV, synced=synced)
    pin = rt._pins[0]
    # The upload may be in flight: the next stage into this set must wait for it, synced or not
    assert pin.event is not None and pin.held is False
    pin.event.synchronize()


def test_row_table_retire_decode_drains_all_handles_on_error_and_sigint(monkeypatch):
    from exllamav3.modules import row_table as rt_mod

    rt = _ram_table()
    pin = rt._acquire_pin(2)
    waited = []

    def wait_with_error(h):
        waited.append(h)
        if h == 101:
            raise RuntimeError("short read")

    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", wait_with_error)
    rt._decode_pending = {"ids": torch.tensor([0, 1]), "pin": pin, "U": 2, "in_order": True, "handles": [101, 102]}
    rt._retire_decode()
    assert waited == [101, 102]
    assert rt._decode_pending is None and pin.held is False

    # SIGINT during first wait: first handle popped & joined, second stays owned by _decode_pending
    pin = rt._acquire_pin(2)
    waited.clear()

    def wait_then_sigint(h):
        waited.append(h)
        if h == 201:
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", wait_then_sigint)
    rt._decode_pending = {"ids": torch.tensor([0, 1]), "pin": pin, "U": 2, "in_order": True, "handles": [201, 202]}
    with pytest.raises(KeyboardInterrupt):
        rt._retire_decode()
    assert waited == [201]
    assert rt._decode_pending is not None and rt._decode_pending["handles"] == [202]
    assert pin.held is True
    # Retiring again joins ONLY the remaining handle (never double-waits 201) and releases pin
    rt._retire_decode()
    assert waited == [201, 202]
    assert rt._decode_pending is None and pin.held is False


def test_row_table_lookup_decode_pending_multi_handle_error_and_sigint(monkeypatch):
    from exllamav3.modules import row_table as rt_mod

    rt = _ram_table()
    ids = torch.tensor([0, 1], dtype=torch.int64)

    # Error on first handle still drains second handle and releases pin
    pin = rt._acquire_pin(2)
    waited = []

    def wait_err(h):
        waited.append(h)
        if h == 301:
            raise RuntimeError("short read")

    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", wait_err)
    rt._decode_pending = {"ids": ids.clone(), "pin": pin, "U": 2, "in_order": True, "handles": [301, 302]}
    with pytest.raises(RuntimeError, match="short read"):
        rt.lookup(ids, 2, _resolve_in_order, lambda rows, p, U: rows, torch.device("cpu"))
    assert waited == [301, 302]
    assert rt._decode_pending is None and pin.held is False

    # SIGINT during first handle restores remaining handle to _decode_pending and keeps pin held
    pin = rt._acquire_pin(2)
    waited.clear()

    def wait_sigint(h):
        waited.append(h)
        if h == 401:
            signal.raise_signal(signal.SIGINT)

    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", wait_sigint)
    rt._decode_pending = {"ids": ids.clone(), "pin": pin, "U": 2, "in_order": True, "handles": [401, 402]}
    with pytest.raises(KeyboardInterrupt):
        rt.lookup(ids, 2, _resolve_in_order, lambda rows, p, U: rows, torch.device("cpu"))
    assert waited == [401]
    assert rt._decode_pending is not None and rt._decode_pending["handles"] == [402]
    assert pin.held is True
    rt.drain_prefetch()
    assert waited == [401, 402]
    assert rt._decode_pending is None and pin.held is False

    # Error + SIGINT on first handle: entry is marked failed, remaining handle is drained,
    # and the corrupted entry is NOT returned to _decode_pending
    pin = rt._acquire_pin(2)
    waited.clear()

    def wait_err_and_sigint(h):
        waited.append(h)
        if h == 451:
            signal.raise_signal(signal.SIGINT)
            raise RuntimeError("short read")

    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", wait_err_and_sigint)
    rt._decode_pending = {"ids": ids.clone(), "pin": pin, "U": 2, "in_order": True, "handles": [451, 452]}
    with pytest.raises(KeyboardInterrupt):
        rt.lookup(ids, 2, _resolve_in_order, lambda rows, p, U: rows, torch.device("cpu"))
    assert waited == [451, 452]
    assert rt._decode_pending is None and pin.held is False


def test_row_table_inline_gather_start_sigint_still_drains_handle(monkeypatch):
    from exllamav3.modules import row_table as rt_mod

    rt = _ram_table()
    rt.on_disk = True
    fake_store = SimpleNamespace(
        _ensure_open=lambda: 3,
        abs_offset=0,
        row_bytes=8,
        num_rows=8,
    )
    rt.stores = [fake_store]
    waited = []
    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", lambda h: waited.append(h))

    def start_then_sigint(*a, **k):
        signal.raise_signal(signal.SIGINT)
        return 601

    monkeypatch.setattr(rt_mod.ext, "ngram_gather_start_cpu", start_then_sigint)
    with pytest.raises(KeyboardInterrupt):
        rt.lookup(torch.tensor([0, 1], dtype=torch.int64), 2, _resolve_in_order, lambda rows, p, U: rows, torch.device("cpu"))
    assert waited == [601]
    assert all(not p.held for p in rt._pins)


@pytest.mark.parametrize("handles_init", [[701, 702], [701]])
def test_row_table_retire_decode_error_plus_sigint_invalidates_stale_entry(monkeypatch, handles_init):
    # Regression (Astra P1-2): a short-read error combined with SIGINT inside _retire_decode()
    # must drain remaining handles and invalidate _decode_pending so a later lookup with the same
    # ids does not return stale/corrupted data from the failed staging buffer.
    from exllamav3.modules import row_table as rt_mod

    rt = RowTable("t", ["t"])
    rt._set_stores([torch.tensor([[41], [42], [43], [44]], dtype=torch.int16)])
    pin = rt._acquire_pin(2)
    pin.packed[:2].fill_(-999)
    ids = torch.tensor([0, 1], dtype=torch.int64)
    waited = []

    def wait_err_and_sigint(h):
        waited.append(h)
        if h == 701:
            signal.raise_signal(signal.SIGINT)
            raise RuntimeError("short read")

    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", wait_err_and_sigint)
    rt._decode_pending = {"ids": ids.clone(), "pin": pin, "U": 2, "in_order": True, "handles": list(handles_init)}
    with pytest.raises(KeyboardInterrupt):
        rt._retire_decode()
    assert waited == list(handles_init)
    assert rt._decode_pending is None and pin.held is False

    # Subsequent lookup with the same ids must perform a fresh read and return [[41], [42]], never -999
    out = rt.lookup(ids, 2, _resolve_in_order, lambda rows, p, U: rows, torch.device("cpu"))
    assert out.tolist() == [[41], [42]]


def test_row_table_gather_rows_sigint_right_after_async_return_drains_handle(monkeypatch):
    # Regression (Astra P1-3): SIGINT arriving immediately when _gather_rows_async() returns (before
    # _wait_handles() begins) must still drain the returned handle before lookup() releases the pin.
    from exllamav3.modules import row_table as rt_mod

    rt = _ram_table()
    rt.on_disk = True
    waited = []
    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", lambda h: waited.append(h))

    def fake_async(uids, out):
        signal.raise_signal(signal.SIGINT)
        return [842]

    monkeypatch.setattr(rt, "_gather_rows_async", fake_async)
    with pytest.raises(KeyboardInterrupt):
        rt.lookup(torch.tensor([0, 1], dtype=torch.int64), 2, _resolve_in_order, lambda rows, p, U: rows, torch.device("cpu"))
    assert waited == [842]
    assert all(not p.held for p in rt._pins)


def test_row_table_prefetch_decode_sigint_during_gather_keeps_ownership(monkeypatch):
    from exllamav3.modules import row_table as rt_mod

    rt = _ram_table()
    rt.on_disk = True
    waited = []
    monkeypatch.setattr(rt_mod.ext, "ngram_gather_wait_cpu", lambda h: waited.append(h))

    def fake_gather(uids, out):
        signal.raise_signal(signal.SIGINT)
        return [501, 502]

    monkeypatch.setattr(rt, "_gather_rows_async", fake_gather)
    with pytest.raises(KeyboardInterrupt):
        rt.prefetch_decode(torch.tensor([0, 1], dtype=torch.int64), 2, _resolve_in_order)
    assert rt._decode_pending is not None
    assert rt._decode_pending["handles"] == [501, 502]
    assert rt._decode_pending["pin"].held is True
    rt.drain_prefetch()
    assert waited == [501, 502]
    assert rt._decode_pending is None and all(not p.held for p in rt._pins)


@pytest.mark.skipif(sys.platform == "win32", reason="mlock is Linux-only")
@pytest.mark.parametrize("fail_at", ["mlock_interrupted", "mlock_enomem", "sigint_after_mlock", "after_lock_tensors"])
def test_host_lock_rolls_back_exactly_what_it_locked(monkeypatch, tmp_path, fail_at):
    from exllamav3.util import memory

    t1 = torch.zeros(4096, dtype=torch.uint8)
    t2 = torch.zeros(4096, dtype=torch.uint8)
    t3 = torch.zeros(4096, dtype=torch.uint8)
    locked, unlocked, calls = [], [], {"mlock": 0}

    class _FakeLibC:
        def mlock(self, addr_p, size_t):
            calls["mlock"] += 1
            addr = addr_p.value
            size = size_t.value
            if calls["mlock"] == 2 and fail_at == "mlock_interrupted":
                raise KeyboardInterrupt
            if calls["mlock"] == 2 and fail_at == "mlock_enomem":
                # the syscall failed: this range is not ours to unlock (part of it may be another lock's)
                ctypes.set_errno(12)
                return -1
            locked.append((addr, size))
            if calls["mlock"] == 2 and fail_at == "sigint_after_mlock":
                signal.raise_signal(signal.SIGINT)     # the lock is held: it must reach the rollback
            return 0

        def munlock(self, addr_p, size_t):
            unlocked.append((addr_p.value, size_t.value))
            return 0

    monkeypatch.setattr(memory, "_libc", _FakeLibC())

    if fail_at == "after_lock_tensors":
        key = "lock.table"
        save_file({f"{key}.trellis": torch.zeros((8, 4), dtype=torch.int16)}, str(tmp_path / "lock.safetensors"))
        stc = SafetensorsCollection(str(tmp_path))
        monkeypatch.setattr(memory, "prepare_host_lock", lambda nbytes, what: None)
        real_lock = memory.lock_host_tensors

        def lock_then_interrupt(tensors, what, done=None):
            res = real_lock(tensors, what, done=done)
            raise KeyboardInterrupt     # between lock_host_tensors returning and RowTable._locked assignment

        monkeypatch.setattr(memory, "lock_host_tensors", lock_then_interrupt)
        rt = RowTable.find(stc, key, "trellis")
        try:
            with pytest.raises(KeyboardInterrupt):
                rt.open(stc, stream_from_disk=False, lock=True)
            assert rt._locked == []
        finally:
            rt.close()
            stc.close()
    else:
        with pytest.raises((KeyboardInterrupt, RuntimeError)):
            memory.lock_host_tensors([t1, t2, t3], "test lock")

    assert locked and sorted(unlocked) == sorted(locked)


def test_routing_std_logits_rejects_bias_and_scale_of_wrong_size():
    E, K = 32, 4
    scores = torch.randn((2, E), dtype=torch.float, device=DEV)
    sel = torch.empty((2, K), dtype=torch.long, device=DEV)
    w = torch.empty((2, K), dtype=torch.half, device=DEV)
    # Upstream routing.cu checks dim 0 of bias and per_expert_scale against num_experts
    with pytest.raises(RuntimeError):
        ext.routing_std_logits(scores, sel, w, None, True, torch.zeros((E + 1,), dtype=torch.half, device=DEV))
    with pytest.raises(RuntimeError):
        ext.routing_std_logits(scores, sel, w, torch.ones((E + 1,), dtype=torch.bfloat16, device=DEV), True, None)
    # The right sizes still route
    ext.routing_std_logits(scores, sel, w, torch.ones((E,), dtype=torch.bfloat16, device=DEV), True,
                           torch.zeros((E,), dtype=torch.half, device=DEV))
    assert torch.equal(sel.cpu(), scores.topk(K, dim=-1).indices.cpu())


def test_ngram_hash_cpu_rejects_bad_output_buffers():
    ids = torch.zeros((1, 4), dtype=torch.int64)
    mult = torch.tensor([1, 2, 3], dtype=torch.int64)
    offs = torch.arange(16, dtype=torch.int64) * 10
    sizes = torch.full((16,), 10, dtype=torch.int64)
    good = lambda dt: torch.empty(32, dtype=dt)
    with pytest.raises(RuntimeError, match="heads must be"):
        ext.ngram_hash_cpu(ids, 2, mult, offs, sizes, 8, 0, good(torch.int64), good(torch.int64), good(torch.int64))
    with pytest.raises(RuntimeError, match="uids and inverse must be"):
        ext.ngram_hash_cpu(ids, 2, mult, offs, sizes, 8, 0, good(torch.int32), good(torch.int64), good(torch.int32))
    with pytest.raises(RuntimeError, match="uids and inverse must be"):
        ext.ngram_hash_cpu(ids, 2, mult, offs, sizes, 8, 0, good(torch.int64), torch.empty(64, dtype=torch.int64)[::2],
                           good(torch.int32))
    assert ext.ngram_hash_cpu(ids, 2, mult, offs, sizes, 8, 0, good(torch.int64), good(torch.int64), good(torch.int32)) > 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.half])
def test_table_embedding_empty_decode_keeps_unquantized_dtype(dtype):
    emb = SimpleNamespace(signs=None, hidden_size=64)
    empty = TableEmbedding.decode(emb, torch.empty((0, 64), dtype=dtype), None, 0)
    full = TableEmbedding.decode(emb, torch.zeros((3, 64), dtype=dtype), None, 3)
    assert empty.dtype == full.dtype == dtype and empty.shape == (0, 64)
