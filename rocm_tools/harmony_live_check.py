#!/usr/bin/env python3
"""Message-format output parsing (Harmony, Muse-Glimmer) on a real model, against a token-id oracle.

exl3_server parses gpt-oss (Harmony) and Muse-Glimmer output with rocm_tools/exl3_server/harmony.py,
from the text and token ids the job streams. This check generates a few chat responses (plain answers, tool calls, a
prompt that makes the model write Harmony markup as text), feeds the stream to HarmonyParser
exactly as the server's ChatOutput does, and compares the result with an oracle built only from
the generated token ids: the ids are cut at the control token ids, each segment is decoded on its
own, and the messages are routed by the same table (docs/plans/harmony-integration.md §5.1).

    rocm_tools/harmony_live_check.py -m <gpt-oss or Muse-Glimmer model> -cs 16384 [model_init flags, e.g. -mcl 26]

Exits nonzero on a mismatch, via os._exit() (native teardown, see RDNA_NOTES.md).
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "rocm_tools" / "exl3_server"))

from exllamav3 import model_init, Generator, Job
from exllamav3.generator.sampler import ArgmaxSampler
import harmony as H
from messages import normalize_messages

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

CASES = [
    ("plain", [{"role": "user", "content": "Explain in three sentences why the sky is blue."}], None, {}),
    ("math", [{"role": "user", "content": "What is 17*23? Answer with the number only."}], None, {}),
    ("pt", [{"role": "user", "content": "Escreva uma função Python curta que verifica se uma string é palíndromo."}], None, {}),
    ("effort_high", [{"role": "user", "content": "Is 221 prime?"}], None, {"reasoning_effort": "high"}),
    ("tool", [{"role": "user", "content": "What's the weather in Lisbon right now?"}], TOOLS, {}),
    ("tool_pt", [{"role": "user", "content": "Como está o tempo em Porto Alegre?"}], TOOLS, {}),
    ("literal_markup", [{"role": "user", "content": "Write the literal text <|channel|>final<|message|> inside a "
                         "code block and explain in one sentence what it is."}], None, {}),
    ("history", None, None, {}),
]

RAW_HISTORY = {
    "harmony": "<|channel|>analysis<|message|>Greet back.<|end|><|start|>assistant<|channel|>final<|message|>Hello! How can I help?",
    "glimmer": " to=self<|message|>Greet back.<|eom|><|start|>assistant to=user<|message|>Hello! How can I help?",
}


def _o_route(fmt_name, header, declared):
    """Independent of harmony.py: (kind, name) from the header text, by the formats' published rules
    (Harmony cookbook; Muse-Glimmer's chat template and response_template)."""
    import re
    m = re.search(r"to=([^\s<]+)", header)
    recipient = m.group(1) if m else None
    if fmt_name == "harmony":
        c = re.search(r"<\|channel\|>\s*(\w+)", header)
        channel = c.group(1) if c else None
        if recipient:
            if recipient.startswith("functions."):
                name = recipient.split(".", 1)[1]
                return ("tool", name) if name in declared else ("undeclared", name)
            return "builtin", recipient
        return ("reasoning" if channel == "analysis" else "content"), None
    if recipient in (None, "user"):
        return "content", None
    if recipient == "self":
        return "reasoning", None
    return ("tool", recipient) if declared else ("undeclared", recipient)


def _o_calls(fmt_name, name, body, tools):
    """Independent of harmony.py: the calls a tool message body holds."""
    import re
    if fmt_name == "harmony":
        return [{"name": name, "arguments": json.loads(body)}]
    types = {t["function"]["name"]: {k: v.get("type") for k, v in t["function"]["parameters"].get("properties", {}).items()}
             for t in tools or []}
    out = []
    for m in re.finditer(r'<atem:invoke name="([^"]+)">(.*?)(?:</atem:invoke>|$)', body, re.S):
        fname, args = m.group(1), {}
        for pm in re.finditer(r'<atem:parameter name="([^"]+)">(.*?)</atem:parameter>', m.group(2), re.S):
            raw = pm.group(2)
            if types.get(fname, {}).get(pm.group(1)) == "string":
                args[pm.group(1)] = raw
            else:
                try:
                    args[pm.group(1)] = json.loads(raw)
                except ValueError:
                    args[pm.group(1)] = raw
        if fname in types:
            out.append({"name": fname, "arguments": args})
    return out


def oracle(ids: list[int], control_ids: dict[int, str], tokenizer, tools, fmt, prime_header = "assistant") -> dict:
    """Messages from the token ids alone: cut at the control ids, each segment decoded on its own,
    routed by _o_route / _o_calls (not by harmony.py's tables)."""
    import torch
    declared = {t["function"]["name"] for t in tools or []}
    out = {"reasoning_content": [], "content": [], "tool_calls": []}
    state, header, seg, body = "header", prime_header, [], ""

    def text(seg):
        return tokenizer.decode(torch.tensor([seg]), decode_special_tokens = True)[0] if seg else ""

    ends = fmt.message_end | fmt.turn_end
    for t in ids + [None]:
        c = control_ids.get(t) if t is not None else None
        if t is not None and c is None:
            seg.append(t)
            continue
        if state == "header":
            header += text(seg)
            seg = []
            if c in fmt.header_controls:
                header += c
            elif c == H.MESSAGE:
                state, body = "body", ""
            elif c == H.START:
                header = ""
            continue
        body += text(seg)
        seg = []
        if c not in ends and c not in (H.START, fmt.implicit_header, None):
            body += c       # another control token inside a body is text
            continue
        kind, name = _o_route(fmt.name, header, declared)
        if kind == "tool":
            out["tool_calls"] += _o_calls(fmt.name, name, body, tools)
        elif kind == "undeclared":
            out["content"].append(None)        # raw text, checked by presence only
        elif kind == "builtin":
            out["reasoning_content"].append(None)
        else:
            out[kind if kind == "content" else "reasoning_content"].append(body)
        state, header = "header", (("assistant" + c) if c is not None and c == fmt.implicit_header else "")
    return out


def main():
    ap = argparse.ArgumentParser(description = __doc__.split("\n")[1])
    model_init.add_args(ap, cache = True)
    ap.add_argument("--max_new", type = int, default = 768)
    args = ap.parse_args()
    model, config, cache, tok = model_init.init(args, progress = False)[:4]
    tok.hf_render_chat_template([{"role": "user", "content": "x"}], add_generation_prompt = True)
    fmt, control_ids = H.detect_format(tok.single_id, str(tok.hf_tokenizer.chat_template))
    if control_ids is None:
        print(" !! not a Harmony or Muse-Glimmer model")
        os._exit(2)
    print(f" -- format: {fmt.name}")
    gen = Generator(model = model, cache = cache, tokenizer = tok, max_batch_size = 1)
    stop = sorted({e for e in config.eos_token_id_list if e is not None})
    piece_table = tok.get_id_to_piece_list(True)
    fails = 0
    for name, raw, tools, kw in CASES:
        if name == "history":
            raw = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": RAW_HISTORY[fmt.name]},
                   {"role": "user", "content": "Name three prime numbers."}]
        if "reasoning_effort" in kw:
            kw = {fmt.effort_kwarg: kw["reasoning_effort"]}
        msgs, _ = normalize_messages(raw, fmt.name)
        ids = tok.hf_chat_template(msgs, add_generation_prompt = True, tools = tools, **kw) if tools else \
            tok.hf_chat_template(msgs, add_generation_prompt = True, **kw)
        prompt = tok.decode(ids, decode_special_tokens = True)[0]
        tail = prompt[prompt.rfind(H.START):]
        p = H.MessageParser(control_ids, tools, stream = False, fmt = fmt)
        p.prime(tail)
        job = Job(input_ids = ids, max_new_tokens = args.max_new, sampler = ArgmaxSampler(),
                  stop_conditions = stop, decode_special_tokens = True)
        gen.enqueue(job)
        acc, all_ids, eos_tok, eos_reason = {}, [], None, None
        while gen.num_remaining_jobs():
            for r in gen.iterate():
                if r.get("stage") != "streaming":
                    continue
                t = r.get("token_ids")
                id_list = t.flatten().tolist() if t is not None else []
                all_ids += id_list
                d = p.feed(r.get("text", ""), id_list or None, [piece_table[i] for i in id_list] or None)
                if r.get("eos"):
                    eos_tok = r.get("eos_triggering_token_str")
                    eos_reason = r.get("eos_reason")
                    if eos_reason == "stop_token":
                        all_ids += r.get("held", {}).get("token_ids", __import__("torch").zeros((1, 0))).flatten().tolist()
                    for k, v in p.flush(eos_tok).items():
                        d[k] = d[k] + v if k in d else v
                for k, v in d.items():
                    acc[k] = acc.get(k, "" if isinstance(v, str) else []) + v
        all_ids = [i for i in all_ids if i not in stop]
        o = oracle(all_ids, control_ids, tok, tools, fmt, prime_header = tail[len(H.START):] if tail.startswith(H.START) else "")
        exp_r = H.SEPARATOR.join(x for x in o["reasoning_content"] if x is not None)
        exp_c = H.SEPARATOR.join(x for x in o["content"] if x is not None)
        got_calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
                     for c in acc.get("tool_calls", [])]
        problems = []
        if None not in o["reasoning_content"] and acc.get("reasoning_content", "") != exp_r:
            problems.append(f"reasoning differs:\n  got {acc.get('reasoning_content', '')!r}\n  exp {exp_r!r}")
        if None not in o["content"] and acc.get("content", "") != exp_c:
            problems.append(f"content differs:\n  got {acc.get('content', '')!r}\n  exp {exp_c!r}")
        if got_calls != o["tool_calls"]:
            problems.append(f"tool calls differ: got {got_calls} exp {o['tool_calls']}")
        if o["tool_calls"] and eos_tok not in fmt.call_end:
            problems.append(f"tool call without the call's stop token (eos {eos_reason} {eos_tok!r})")
        for k in ("reasoning_content", "content"):
            if name != "literal_markup" and "<|" in acc.get(k, ""):
                problems.append(f"markup in {k}")
        fails += bool(problems)
        print(f" {'FAIL' if problems else 'ok'} {name}: eos {eos_reason} {eos_tok or ''}, "
              f"{len(all_ids)} tokens, reasoning {len(acc.get('reasoning_content', ''))} chars, "
              f"content {len(acc.get('content', ''))} chars, calls {got_calls}")
        if name == "literal_markup":
            print(f"    content: {acc.get('content', '')[:300]!r}")
        for pr in problems:
            print("    " + pr)
    print(f" -- {len(CASES)} cases, {fails} mismatch(es)")
    sys.stdout.flush()
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()
