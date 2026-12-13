#!/usr/bin/env python3
"""Generator recovery (recover_generator / generator_watchdog), no GPU, model or pytest needed:
python test_recovery.py

The shared AsyncGenerator stops for good on its first unhandled exception. The server recreates it
when the error is not a GPU fault, within --generator_recoveries per hour. Here the generator is a
stand-in with the AsyncGenerator surface the server uses (error, close); the real library path (a
sampler that raises inside Generator.iterate, a NaN draft score with -dds) is exercised on a GPU by
tests_live/fault_server.py."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fastapi.testclient import TestClient
import server as S


class FakeGenerator:
    made = 0

    def __init__(self):
        FakeGenerator.made += 1
        self.error = None
        self.closed = False

    async def close(self):
        self.closed = True


def setup(limit = 3):
    S.state.args = S.build_parser().parse_args(["-m", "/modelo", "-grec", str(limit)])
    S.state.recoveries = []
    S.state.last_generator_error = None
    S.state.generator = FakeGenerator()
    S.make_async_generator = FakeGenerator
    return S.state.generator


def run(coro):
    return asyncio.run(coro)


def test_cli_recovery_is_opt_in():
    assert S.build_parser().parse_args(["-m", "/m"]).generator_recoveries == 0
    assert S.build_parser().parse_args(["-m", "/m", "-grec", "3"]).generator_recoveries == 3


def test_recovers_from_a_library_error():
    old = setup()
    old.error = ValueError("cannot convert float NaN to integer")
    assert run(S.recover_generator(old, old.error)) is True
    assert old.closed and S.state.generator is not old and S.state.generator.error is None
    assert len(S.state.recoveries) == 1
    assert S.state.last_generator_error == "ValueError: cannot convert float NaN to integer"


def test_limit_per_hour():
    setup(limit = 2)
    for _ in range(2):
        g = S.state.generator
        g.error = RuntimeError("sampler failed")
        assert run(S.recover_generator(g, g.error))
    g = S.state.generator
    g.error = RuntimeError("sampler failed")
    assert run(S.recover_generator(g, g.error)) is False
    assert S.state.generator is g and not g.closed


def test_old_recoveries_leave_the_window():
    setup(limit = 1)
    S.state.recoveries = [S.time.monotonic() - S.RECOVERY_WINDOW_S - 1]
    g = S.state.generator
    g.error = RuntimeError("x")
    assert run(S.recover_generator(g, g.error)) is True


def test_disabled_with_zero():
    g = setup(limit = 0)
    g.error = RuntimeError("x")
    assert run(S.recover_generator(g, g.error)) is False
    assert S.state.generator is g


def test_device_faults_are_not_recovered():
    class AcceleratorError(RuntimeError):
        pass
    for error in (RuntimeError("HIP error: an illegal memory access was encountered"),
                  RuntimeError("CUDA error: device-side assert triggered"),
                  AcceleratorError("anything")):
        g = setup()
        g.error = error
        assert S.device_fault(error) is not None, error
        assert run(S.recover_generator(g, error)) is False, error
        assert S.state.generator is g


def test_device_check_failure_blocks_recovery():
    g = setup()
    real = S.torch.cuda.device_count
    S.torch.cuda.device_count = lambda: 1
    real_sync = S.torch.cuda.synchronize
    def broken_sync(*a, **k):
        raise RuntimeError("HIP runtime not responding")
    S.torch.cuda.synchronize = broken_sync
    try:
        g.error = ValueError("x")
        assert run(S.recover_generator(g, g.error)) is False
    finally:
        S.torch.cuda.device_count, S.torch.cuda.synchronize = real, real_sync


def test_failed_close_prevents_cache_reuse():
    gen = setup()
    count = FakeGenerator.made

    async def broken_close():
        raise RuntimeError("failed to drain cache")

    gen.close = broken_close
    gen.error = ValueError("invalid sample")
    assert run(S.recover_generator(gen, gen.error)) is False
    assert S.state.generator is gen and FakeGenerator.made == count


def test_failed_recreation_keeps_503():
    g = setup()
    def boom():
        raise RuntimeError("out of memory while recreating")
    S.make_async_generator = boom
    g.error = ValueError("x")
    assert run(S.recover_generator(g, g.error)) is False
    assert S.state.generator is g


def test_watchdog_recovers_and_keeps_watching():
    setup(limit = 5)

    async def scenario():
        task = asyncio.create_task(S.generator_watchdog(poll = 0.01))
        for i in range(3):
            g = S.state.generator
            g.error = RuntimeError(f"failure {i}")
            for _ in range(200):
                await asyncio.sleep(0.01)
                if S.state.generator is not g:
                    break
            assert S.state.generator is not g, i
        assert not task.done()
        task.cancel()
    run(scenario())
    assert len(S.state.recoveries) == 3


def test_watchdog_stops_when_not_recovering():
    setup(limit = 0)
    S.state.args.keep_on_fatal = True

    async def scenario():
        task = asyncio.create_task(S.generator_watchdog(poll = 0.01))
        S.state.generator.error = RuntimeError("x")
        await asyncio.wait_for(task, 2)
    run(scenario())


def test_health_and_props():
    g = setup()
    S.state.model_name = "teste"
    client = TestClient(S.app)     # not entered: the lifespan (model, real generator) does not run
    assert client.get("/health").json() == {"status": "ok"}
    g.error = ValueError("cannot convert float NaN to integer")
    r = client.get("/health")
    assert r.status_code == 503 and "NaN" in r.json()["error"]
    assert run(S.recover_generator(g, g.error))
    assert client.get("/health").json() == {"status": "ok"}
    p = client.get("/props").json()["generator_recoveries"]
    assert p["last_hour"] == 1 and p["limit"] == 3 and "NaN" in p["last_error"], p


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
