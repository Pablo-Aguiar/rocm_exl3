#!/usr/bin/env python3
"""Prompt building with a REAL checkpoint's config, tokenizer and chat template, through the
installed exllamav3 (no mocks, no GPU: nothing is loaded to a device).

    EXL3_TEST_MODEL_DIRS=/models/Qwen-exl3:/models/Glimmer-exl3 python test_tokenizer_real.py

Without EXL3_TEST_MODEL_DIRS every test is skipped (and says so). For each directory it checks the
server's own code paths on that model: chat-format detection, template rendering with tools and
template variables, reasoning-open detection, completion prompts, stop tokens, the DRY sampler with
the real vocabulary and, on a checkpoint with a vision component, the image placeholder and the
vision class's embedding entry point. What it does not cover: generation, caches, image encoding."""

import inspect
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exllamav3 import Config, Tokenizer
from exllamav3.generator.sampler import CustomSampler
import dry_sampler as D
import harmony
import server as S

TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def model_dirs() -> list[Path]:
    raw = os.environ.get("EXL3_TEST_MODEL_DIRS", "")
    return [Path(p) for p in raw.split(os.pathsep) if p]


def load_state(model_dir: Path):
    """The state main() builds before serving, minus everything that needs a device"""
    S.state.args = S.build_parser().parse_args(["-m", str(model_dir), "-no_webui"])
    S.state.config = Config.from_directory(str(model_dir))
    S.state.tokenizer = Tokenizer.from_config(S.state.config)
    S.state.default_template_kwargs = {}
    stop = set(t for t in (S.state.config.eos_token_id_list or []) if t is not None)
    if S.state.tokenizer.eos_token_id is not None:
        stop.add(S.state.tokenizer.eos_token_id)
    S.state.stop_token_ids = sorted(stop)
    S.state.tokenizer.hf_render_chat_template([{"role": "user", "content": "ping"}], add_generation_prompt = True)
    S.state.has_chat_template = True
    S.resolve_chat_format(S.state.args)


def check_model(model_dir: Path):
    load_state(model_dir)
    tok, fmt = S.state.tokenizer, S.chat_format()
    print(f"     format {fmt}, vocab {tok.actual_vocab_size}, stop ids {S.state.stop_token_ids}")
    assert S.state.stop_token_ids, "no stop tokens"
    assert fmt in ("plain", "harmony", "glimmer", "hy4")

    # Chat prompt with a system message, tools and a template variable
    req = S.ChatCompletionRequest(messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Weather in Lisbon?"}], tools = TOOLS,
        chat_template_kwargs = {"enable_thinking": True})
    ids, embs = S.chat_prompt_ids(req)
    assert ids.dim() == 2 and ids.shape[0] == 1 and ids.shape[1] > 10 and embs == []
    text = tok.decode(ids, decode_special_tokens = True)[0]
    assert "Lisbon" in text and "get_weather" in text, text[-400:]
    if fmt == "hy4":
        # enable_thinking reaches the template as reasoning_effort (hy4.template_kwargs)
        assert S.prompt_opens_reasoning(ids) and "reasoning_effort:high" in text, text[-200:]
        req.chat_template_kwargs = {"enable_thinking": False}
        off = S.chat_prompt_ids(req)[0]
        assert not S.prompt_opens_reasoning(off) and "reasoning_effort:no_think" in tok.decode(
            off, decode_special_tokens = True)[0]
        import hy4
        assert req._hy4_prefix == hy4.THINK_OPEN + hy4.THINK_CLOSE
        # Continuations: the parsers' starting text is the turn as rendered, whatever its length or form
        for last, prefix in (
                ({"role": "assistant", "content": "", "reasoning_content": "step " * 3000}, hy4.THINK_OPEN + "step " * 3000),
                ({"role": "assistant", "content": ["Olá", " mundo"]}, "Olá mundo"),
                ({"role": "assistant", "content": hy4.THINK_OPEN + "p" + hy4.THINK_CLOSE + "Ans"},
                 hy4.THINK_OPEN + "p" + hy4.THINK_CLOSE + "Ans"),
                # Raw text kept as sent: a closed block stays closed, an empty one stays, spacing kept
                ({"role": "assistant", "content": hy4.THINK_OPEN + "plan" + hy4.THINK_CLOSE},
                 hy4.THINK_OPEN + "plan" + hy4.THINK_CLOSE),
                ({"role": "assistant", "content": hy4.THINK_OPEN + hy4.THINK_CLOSE},
                 hy4.THINK_OPEN + hy4.THINK_CLOSE),
                ({"role": "assistant", "content": hy4.THINK_OPEN + "plan" + hy4.THINK_CLOSE + "\nAnswer"},
                 hy4.THINK_OPEN + "plan" + hy4.THINK_CLOSE + "\nAnswer")):
            req = S.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"}, last],
                                          continue_final_message = True, add_generation_prompt = False)
            ids, _ = S.chat_prompt_ids(req)
            assert req._hy4_prefix == prefix, req._hy4_prefix[:80]
            assert tok.decode(ids, decode_special_tokens = True)[0].endswith(prefix[-200:])
        # A turn with tool_calls can't be continued (the template's tool_calls branch wins): refused
        tc = [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}]
        req = S.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Checking", "reasoning_content": "plan", "tool_calls": tc}],
            continue_final_message = True, add_generation_prompt = False)
        try:
            S.chat_prompt_ids(req)
            raise AssertionError("continuing a turn with tool_calls was accepted")
        except S.HTTPException as e:
            assert e.status_code == 400
        # Last message from the assistant, not continued: the template opens no turn, so no reasoning state
        req = S.ChatCompletionRequest(messages = [{"role": "user", "content": "hi"},
                                                  {"role": "assistant", "content": "Done."}])
        S.chat_prompt_ids(req)
        assert req._hy4_prefix == "", req._hy4_prefix

    # Multi-turn with an assistant tool call and a tool result (history normalisation)
    req = S.ChatCompletionRequest(messages = [
        {"role": "user", "content": "Weather in Lisbon?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Lisbon\"}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "21 C, sunny"},
        {"role": "user", "content": "And tomorrow?"}], tools = TOOLS)
    ids, _ = S.chat_prompt_ids(req)
    text = tok.decode(ids, decode_special_tokens = True)[0]
    assert "21 C, sunny" in text and "tomorrow" in text

    # Template capabilities as /props reports them
    caps = S.template_caps(str(getattr(tok.hf_tokenizer, "chat_template", "") or ""),
                           harmony = S.state.msg_format is harmony.HARMONY)
    assert caps["supports_tools"], caps
    S.prompt_opens_reasoning(ids)         # runs on the real ids; value depends on the template

    # Completion prompt (string and token list)
    c = S.completion_prompt_ids(S.CompletionRequest(prompt = "Hello"))
    assert c.dim() == 2 and c.shape[1] >= 1
    c = S.completion_prompt_ids(S.CompletionRequest(prompt = [1, 2, 3]))
    assert c.tolist() == [[1, 2, 3]]

    # DRY with the real vocabulary: breaker ids from the tokenizer, built into the custom stack
    breakers = D.breaker_token_ids(tok, tuple(S.DEFAULT_DRY_BREAKERS))
    assert breakers.numel() >= 1
    s = S.make_sampler(S.SamplingFields(dry_multiplier = 0.8))
    # SS_DRY needs the past ids: the built sampler must ask the generator for them
    assert isinstance(s, CustomSampler) and s.reqs_past_ids

    # Vision: placeholder text and the embedding entry point of this architecture's vision class
    if "vision" in S.state.config.model_classes:
        ph = S.image_placeholder()
        assert ph and tok.encode(ph, encode_special_tokens = True).numel() >= 1
        cls = S.state.config.model_classes["vision"]
        fn = getattr(cls, "get_image_embeddings", None)
        assert callable(fn), cls
        params = inspect.signature(fn).parameters
        assert "tokenizer" in params and "image" in params, list(params)
        print(f"     vision: {cls.__name__}, placeholder {ph!r}")


def test_real_checkpoints():
    dirs = model_dirs()
    if not dirs:
        print("SKIP test_real_checkpoints: EXL3_TEST_MODEL_DIRS is not set")
        return "skipped"
    for d in dirs:
        assert (d / "config.json").exists(), f"{d} is not a model directory"
        print(f"  -- {d.name}")
        check_model(d)


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    skipped = 0
    for name, fn in tests:
        if fn() == "skipped":
            skipped += 1
        else:
            print(f"ok  {name}")
    print(f"{len(tests) - skipped} tests passed, {skipped} skipped")
