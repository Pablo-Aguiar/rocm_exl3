#!/usr/bin/env python3
"""-ntsamp / --no_think_sampling: sampling defaults for chat requests whose template kwargs turn reasoning off
(Qwen's instruct set; the reasoning set stays on -temp/-topp/...). No GPU, model or pytest needed:
python test_no_think_sampling.py
- The option is validated at startup: JSON object, known keys, finite numbers, top_k a whole number >= 0.
- chat_prompt_ids marks the request from the rendered prompt: outside a <think> block (enable_thinking false,
  Qwen4's reasoning_effort "off") it is sampled with the profile; inside one (reasoning on, or a continuation of
  an open block) it is not. Message-structured formats (Harmony, Muse-Glimmer) never are.
- A value the request sends wins over the profile; without the profile nothing changes."""
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import hy4
import server as S

ARGS = NS(
    penalty_range = 1024, temperature = 1.0, min_p = 0.0, top_k = 20, top_p = 0.95,
    repetition_penalty = 1.0, presence_penalty = 0.0, frequency_penalty = 0.0,
    temperature_first = False, xtc_probability = 0.0, xtc_threshold = 0.1,
    dry_multiplier = 0.0, dry_base = 1.75, dry_allowed_length = 2, dry_penalty_last_n = -1,
    adaptive_target = 1.0, adaptive_decay = 0.0,
)
INSTRUCT = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}


def qwen4_tail(msgs, kw):
    """The end of the prompt Qwen4's template renders: an open <think> with reasoning on, a closed empty block
    with enable_thinking false or reasoning_effort "off" (the template reads the effort when enable_thinking is
    unset), or the continued assistant text as given."""
    if kw.get("continue_final_message"):
        return msgs[-1]["content"][-40:]
    off = kw.get("enable_thinking") is False or (kw.get("enable_thinking") is None and kw.get("reasoning_effort") == "off")
    return "<|im_start|>assistant\n<think>\n\n</think>\n\n" if off else "<|im_start|>assistant\n<think>\n"


@contextmanager
def stub_state(profile, default_kwargs = None, msg_format = None, dialect = None):
    """server.state is shared by every test module of one pytest run: put back what was there."""
    names = ("args", "no_think_sampling", "has_chat_template", "msg_format", "tokenizer",
             "default_template_kwargs", "model_name", "tag_dialect")
    saved = {n: getattr(S.state, n, None) for n in names}
    seen = []
    S.state.args = ARGS
    S.state.no_think_sampling = profile
    S.state.has_chat_template = True
    S.state.msg_format = msg_format
    S.state.tag_dialect = dialect
    S.state.default_template_kwargs = default_kwargs or {}
    S.state.tokenizer = NS(hf_chat_template = lambda msgs, add_generation_prompt = True, **kw:
                           seen.append((msgs, kw)) or torch.tensor([[1, 2, 3]]),
                           decode = lambda ids, decode_special_tokens = False: [qwen4_tail(*seen[-1])])
    saved_combo = S.ComboSampler
    S.ComboSampler = lambda **kw: kw          # the resolved values, instead of a sampler object
    try:
        yield seen
    finally:
        S.ComboSampler = saved_combo
        for n, v in saved.items():
            setattr(S.state, n, v)


def sample_for(**request):
    req = S.ChatCompletionRequest(messages = [{"role": "user", "content": "oi"}], **request)
    S.chat_prompt_ids(req)
    return req, S.make_sampler(req)


def test_parse():
    assert S.parse_no_think_sampling(None) is None
    assert S.parse_no_think_sampling('{"temperature": 0.7, "top_k": 20.0}') == {"temperature": 0.7, "top_k": 20}
    assert isinstance(S.parse_no_think_sampling('{"top_k": 20}')["top_k"], int)
    edge = '{"temperature": 0, "top_p": 1, "min_p": 0, "repetition_penalty": 1.05, "presence_penalty": -0.5}'
    assert S.parse_no_think_sampling(edge)["top_p"] == 1.0
    for bad in ('[1]', 'nao json', '{"temp": 0.7}', '{"top_k": 2.5}', '{"top_k": -1}',
                '{"temperature": "0.7"}', '{"temperature": true}', '{"temperature": NaN}', '{"temperature": Infinity}',
                '{"temperature": -0.1}', '{"top_p": 1.2}', '{"top_p": -0.1}', '{"min_p": 1.5}',
                '{"repetition_penalty": 0}', '{"repetition_penalty": -1}', '{"top_k": 1e30}'):
        try:
            S.parse_no_think_sampling(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad}")


def test_reasoning_off_uses_the_profile():
    with stub_state(INSTRUCT) as seen:
        req, k = sample_for(chat_template_kwargs = {"enable_thinking": False})
        assert req._no_think and seen[-1][1]["enable_thinking"] is False
        assert (k["temperature"], k["top_p"], k["top_k"], k["pres_p"]) == (0.7, 0.8, 20, 1.5), k
        assert k["min_p"] == 0.0 and k["rep_p"] == 1.0          # keys the profile leaves out: the CLI's


def test_reasoning_on_or_unset_keeps_the_cli_defaults():
    with stub_state(INSTRUCT):
        for request in ({}, {"chat_template_kwargs": {"enable_thinking": True}}, {"reasoning_effort": "none"}):
            req, k = sample_for(**request)
            assert not req._no_think, request
            assert (k["temperature"], k["top_p"], k["pres_p"]) == (1.0, 0.95, 0.0), (request, k)


def test_request_values_win_over_the_profile():
    with stub_state(INSTRUCT):
        _, k = sample_for(chat_template_kwargs = {"enable_thinking": False}, temperature = 0.2, presence_penalty = 0.0)
        assert (k["temperature"], k["pres_p"], k["top_p"]) == (0.2, 0.0, 0.8), k


def test_ctk_default_and_request_override():
    # -ctk '{"enable_thinking": false}' turns reasoning off for every request that does not turn it back on
    with stub_state(INSTRUCT, default_kwargs = {"enable_thinking": False}):
        req, k = sample_for()
        assert req._no_think and k["temperature"] == 0.7
        req, k = sample_for(chat_template_kwargs = {"enable_thinking": True})
        assert not req._no_think and k["temperature"] == 1.0


def test_qwen4_reasoning_effort_off():
    with stub_state(INSTRUCT):
        req, k = sample_for(reasoning_effort = "off")
        assert req._no_think and k["temperature"] == 0.7
        req, k = sample_for(chat_template_kwargs = {"reasoning_effort": "off", "enable_thinking": True})
        assert not req._no_think and k["temperature"] == 1.0


def test_continuation_inside_reasoning_is_reasoning():
    with stub_state(INSTRUCT, default_kwargs = {"enable_thinking": False}):
        msgs = [{"role": "user", "content": "oi"}, {"role": "assistant", "content": "<think>\nStep 1, then"}]
        req = S.ChatCompletionRequest(messages = msgs, continue_final_message = True, add_generation_prompt = False)
        S.chat_prompt_ids(req)
        assert not req._no_think and S.make_sampler(req)["temperature"] == 1.0
        msgs[-1]["content"] = "<think>\nplan\n</think>\n\nThe answer"
        req = S.ChatCompletionRequest(messages = msgs, continue_final_message = True, add_generation_prompt = False)
        S.chat_prompt_ids(req)
        assert req._no_think


def test_message_structured_formats_never():
    # Harmony / Muse-Glimmer ignore enable_thinking and reason in their own channels
    fmt = NS(name = "harmony", effort_kwarg = "reasoning_effort", reasoning_field = "thinking")
    with stub_state(INSTRUCT, msg_format = fmt):
        S.state.tokenizer.decode = lambda ids, decode_special_tokens = False: ["<|start|>assistant"]
        req, k = sample_for(chat_template_kwargs = {"enable_thinking": False})
        assert not req._no_think and k["temperature"] == 1.0


def test_hy4_no_think():
    # Hy4 reads reasoning_effort: enable_thinking false (or reasoning_effort none) becomes no_think there, and the
    # template closes the block; with reasoning on the generation prompt opens <think:opensource>
    def hy4_tail(msgs, kw):
        if kw.get("reasoning_effort") == hy4.NO_THINK:
            return hy4.TURN_MIDDLE + hy4.THINK_OPEN + hy4.THINK_CLOSE
        return hy4.TURN_MIDDLE + hy4.THINK_OPEN
    with stub_state(INSTRUCT, dialect = hy4.NAME) as seen:
        S.state.tokenizer.decode = lambda ids, decode_special_tokens = False: [hy4_tail(*seen[-1])]
        for request in ({"chat_template_kwargs": {"enable_thinking": False}}, {"reasoning_effort": "none"}):
            req, k = sample_for(**request)
            assert req._no_think and seen[-1][1]["reasoning_effort"] == hy4.NO_THINK, (request, seen[-1][1])
            assert k["temperature"] == 0.7, k
        req, k = sample_for(chat_template_kwargs = {"enable_thinking": True})
        assert not req._no_think and k["temperature"] == 1.0


def test_long_hy4_continuation_keeps_reasoning_defaults():
    with stub_state(INSTRUCT, dialect = hy4.NAME):
        S.state.tokenizer.decode = lambda *a, **kw: [" tail" * 4096]
        req = S.ChatCompletionRequest(
            messages = [{"role": "user", "content": "hi"},
                        {"role": "assistant", "content": hy4.THINK_OPEN + " tail" * 5000}],
            continue_final_message = True, add_generation_prompt = False,
        )
        S.chat_prompt_ids(req)
        assert not req._no_think and S.sampling_defaults(req) is ARGS


def test_quoted_hy4_tag_in_answer_does_not_resume_reasoning():
    with stub_state(INSTRUCT, dialect = hy4.NAME):
        prefix = hy4.THINK_OPEN + "plan" + hy4.THINK_CLOSE + "Write " + hy4.THINK_OPEN
        req = S.ChatCompletionRequest(
            messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": prefix}],
            continue_final_message = True, add_generation_prompt = False,
        )
        S.chat_prompt_ids(req)
        assert req._no_think and S.make_sampler(req)["temperature"] == 0.7


def test_without_the_profile_nothing_changes():
    with stub_state(None):
        req, k = sample_for(chat_template_kwargs = {"enable_thinking": False})
        assert not req._no_think and k["temperature"] == 1.0 and k["top_p"] == 0.95
        assert S.sampling_defaults(req) is ARGS


def test_completions_requests_are_untouched():
    # /v1/completions has no template kwargs: its fields object has no _no_think and keeps the CLI defaults
    with stub_state(INSTRUCT):
        k = S.make_sampler(S.SamplingFields())
        assert k["temperature"] == 1.0, k


def test_props_reports_the_profile():
    from fastapi.testclient import TestClient
    with stub_state(INSTRUCT):
        S.state.model_name = "teste"
        S.state.args = NS(**vars(ARGS), model_dir = "/modelo", autosplit_max_batch_size = 1, ngram_ram = False)
        assert TestClient(S.app).get("/props").json()["no_think_sampling"] == INSTRUCT


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
