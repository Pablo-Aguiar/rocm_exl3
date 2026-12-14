#!/usr/bin/env python3
"""The three streamed endpoints and their shared lifecycle (stream_job), no GPU or model:
python test_streams.py

Successful streams of /v1/chat/completions, /v1/completions and llama.cpp's /completion (event
shapes, closing events, usage, token ids), and stream_job's cancellation rules: a stream closed
before the job ended cancels it, a finished job is not cancelled, a client disconnect is left to
DisconnectWatch. Failures mid-stream are in test_errors.py."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from fastapi.testclient import TestClient
import server as S

FINAL = {"eos": True, "eos_reason": "stop_token", "eos_triggering_token_str": "<|im_end|>",
         "prompt_tokens": 3, "cached_tokens": 1, "new_tokens": 2, "time_prefill": 0.1, "time_generate": 0.2}


class FakeJob:
    """AsyncJob stand-in: 'Olá' then ' mundo' with the final stats; or endless if slow"""
    def __init__(self, slow = False):
        self.slow = slow
        self.cancelled = False

    async def __aiter__(self):
        if self.slow:
            while not self.cancelled:
                yield {"text": "x", "token_ids": torch.tensor([[7]])}
                await asyncio.sleep(0.01)
            return
        yield {"text": "Olá", "token_ids": torch.tensor([[10]])}
        yield {"text": " mundo", "token_ids": torch.tensor([[11]]), **FINAL}

    async def cancel(self):
        self.cancelled = True

    def constrain_output_now(self, text):
        pass


class FakeTokenizer:
    def decode(self, ids, decode_special_tokens = False):
        return [""]


jobs: list[FakeJob] = []


def fake_make_job(*args, **kwargs):
    jobs.append(FakeJob())
    return jobs[-1]


S.check_auth = lambda request: None
S.completion_prompt_ids = lambda body: torch.zeros((1, 3), dtype = torch.long)
S.chat_prompt_ids = lambda body: (torch.zeros((1, 3), dtype = torch.long), [])
S.token_budget = lambda prompt_len, requested: 16
S.make_job = fake_make_job
S.state.model_name = "teste"
S.state.context_length = 4096
S.state.tokenizer = FakeTokenizer()
S.state.args = SimpleNamespace(reasoning_format = "none")
S.state.reasoning_default = "none"
S.state.msg_format = None
client = TestClient(S.app)


def events(text: str) -> list:
    return [line[6:] for line in text.splitlines() if line.startswith("data: ")]


def test_chat_stream():
    S.state.running_chats.clear()
    r = client.post("/v1/chat/completions", json = {"messages": [{"role": "user", "content": "x"}], "stream": True,
                                                   "stream_options": {"include_usage": True}, "timings_per_token": True})
    ev = events(r.text)
    assert ev[-1] == "[DONE]", ev
    chunks = [json.loads(e) for e in ev[:-1]]
    assert all(c["object"] == "chat.completion.chunk" and c["model"] == "teste" for c in chunks)
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks[:-1])
    assert text == "Olá mundo", text
    last = chunks[-2]
    assert chunks[-1]["choices"] == [] and "usage" not in last
    assert last["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert last["timings"]["predicted_n"] == 2 and last["timings"]["cache_n"] == 1
    assert "usage" not in chunks[1] and S.state.running_chats == {}
    assert not jobs[-1].cancelled


def test_chat_non_stream_body():
    r = client.post("/v1/chat/completions", json = {"messages": [{"role": "user", "content": "x"}]}).json()
    assert r["object"] == "chat.completion" and r["choices"][0]["message"]["content"] == "Olá mundo"
    assert r["usage"]["total_tokens"] == 5 and "timings" not in r


def test_completion_stream():
    r = client.post("/v1/completions", json = {"prompt": "x", "stream": True})
    ev = events(r.text)
    assert ev[-1] == "[DONE]"
    chunks = [json.loads(e) for e in ev[:-1]]
    assert [c["choices"][0]["text"] for c in chunks] == ["Olá", " mundo", ""]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop" and "usage" not in chunks[-1]
    assert all(c["object"] == "text_completion" for c in chunks)


def test_completion_non_stream_body():
    r = client.post("/v1/completions", json = {"prompt": "x", "n": 2}).json()
    assert [c["text"] for c in r["choices"]] == ["Olá mundo", "Olá mundo"] and r["usage"]["total_tokens"] == 7


def test_native_stream_and_tokens():
    r = client.post("/completion", json = {"prompt": "x", "stream": True, "return_tokens": True})
    ev = [json.loads(e) for e in events(r.text)]
    assert [e["content"] for e in ev[:-1]] == ["Olá", " mundo"] and not any(e["stop"] for e in ev[:-1])
    last = ev[-1]
    assert last["stop"] and last["stop_type"] == "eos" and last["tokens"] == [10, 11]
    assert (last["tokens_predicted"], last["tokens_evaluated"], last["tokens_cached"]) == (2, 3, 1)
    assert "[DONE]" not in r.text


def test_native_non_stream_tokens():
    r = client.post("/completion", json = {"prompt": "x", "return_tokens": True}).json()
    assert r["content"] == "Olá mundo" and r["tokens"] == [10, 11] and r["tokens_predicted"] == 2


def test_native_maps_extended_samplers():
    seen = {}
    S.make_job = lambda sf, *a, **k: (seen.update(sf = sf), FakeJob())[1]
    try:
        client.post("/completion", json = {"prompt": "x", "dry_multiplier": 0.8, "xtc_probability": 0.5,
                                           "repeat_penalty": 1.1})
    finally:
        S.make_job = fake_make_job
    sf = seen["sf"]
    assert sf.dry_multiplier == 0.8 and sf.xtc_probability == 0.5 and sf.repetition_penalty == 1.1


class FakeRequest:
    def __init__(self, gone = False):
        self.gone = gone

    async def is_disconnected(self):
        return self.gone


def one(r):
    yield r["text"]


def test_failed_response_start_cancels_unconsumed_job():
    async def scenario():
        job = FakeJob(slow = True)
        stream = S.stream_job(FakeRequest(), job, "t", one, lambda final: ["end"])
        response = S.CancellingStreamResponse(job, stream)

        async def fail(message):
            assert message["type"] == "http.response.start"
            raise OSError("disconnected")

        async def receive():
            await asyncio.Event().wait()

        try:
            await response({"type": "http", "method": "POST"}, receive, fail)
        except Exception as exc:
            assert "disconnected" in repr(exc), exc
        assert job.cancelled

    asyncio.run(scenario())


def test_stream_job_closed_early_cancels():
    async def scenario():
        job = FakeJob(slow = True)
        gen = S.stream_job(FakeRequest(), job, "t", one, lambda final: ["end"])
        assert await gen.__anext__() == "x"
        await gen.aclose()
        return job
    assert asyncio.run(scenario()).cancelled


def test_stream_job_finished_job_not_cancelled():
    async def scenario():
        job = FakeJob()
        out = [e async for e in S.stream_job(FakeRequest(), job, "t", one, lambda final: [final["eos_reason"]],
                                             first = "start")]
        return job, out
    job, out = asyncio.run(scenario())
    assert out == ["start", "Olá", " mundo", "stop_token"] and not job.cancelled


def test_stream_job_disconnect_left_to_watch():
    async def scenario():
        job = FakeJob(slow = True)
        out = [e async for e in S.stream_job(FakeRequest(gone = True), job, "t", one, lambda final: ["end"])]
        return job, out
    job, out = asyncio.run(scenario())
    assert job.cancelled and "end" not in out


def test_stream_job_scope_held_while_streaming():
    from contextlib import contextmanager
    log = []

    @contextmanager
    def scope():
        log.append("in")
        yield
        log.append("out")

    async def scenario():
        return [e async for e in S.stream_job(FakeRequest(), FakeJob(), "t", one, lambda f: [], scope = scope())]
    asyncio.run(scenario())
    assert log == ["in", "out"]


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
