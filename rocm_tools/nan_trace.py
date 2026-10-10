#!/usr/bin/env python3
"""Non-finite activation trace: find the first module whose output is inf/NaN during prefill.

A NaN in the hidden state reaches the MoE router, whose top-k kernels never pick a NaN key and
leave -1 in selected_experts; the torch/fused MoE path then fails in torch.bincount ("bincount
only supports 1-d non-negative integral inputs"), far from the module that produced the NaN.
This wraps forward() on every module down to --depth levels, synchronizes after each call and
reports the first output (in call order) that holds a non-finite value, plus every routing call
that selected a negative expert id. Diagnosis only: the per-module sync makes prefill slow.

    rocm_tools/nan_trace.py -m <model> -cs 32768 [model_init flags, e.g. -mcl 38 -mct 18 -cq 6]
    rocm_tools/nan_trace.py -m <model> -cs 32768 --file prompt.txt --tokens 16000

The prompt is --file (default: this repo's README.md and server sources, which are long and
code-heavy like a WebUI tool-use context), repeated up to --tokens tokens. Exits 1 on the
first non-finite output, 0 when the whole prefill stays finite.

Exits via os._exit(): processes that load a model segfault in native teardown after all work
completes (see RDNA_NOTES.md).
"""

import argparse
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import torch
from exllamav3 import model_init, Generator, Job
from exllamav3.generator.sampler import ArgmaxSampler
from exllamav3.modules import block_sparse_mlp as _bsm
from exllamav3.model import moe_cpu_host as _mch

DEFAULT_FILES = [
    "README.md",
    "rocm_tools/exl3_server/server.py",
    "exllamav3/modules/block_sparse_mlp.py",
    "exllamav3/model/moe_cpu_host.py",
]

state = {"calls": 0, "first_bad": None, "neg_sel": 0}
recon = {"calls": 0, "inf": 0, "max_h": 0.0, "max_f": 0.0}
FP16_MAX = 65504.0


def describe(t: torch.Tensor) -> str:
    f = t.float()
    fin = torch.isfinite(f)
    n_bad = int((~fin).sum().item())
    n_nan = int(torch.isnan(f).sum().item())
    amax = float(f[fin].abs().max().item()) if bool(fin.any()) else float("nan")
    return f"{n_bad}/{t.numel()} non-finite ({n_nan} NaN), max |finite| {amax:.4g}, dtype {t.dtype}, shape {tuple(t.shape)}"


def wrap(module, depth, max_depth):
    orig = module.forward

    def forward(x, *args, **kwargs):
        if state["first_bad"] is not None:
            return orig(x, *args, **kwargs)
        x_ok = not (isinstance(x, torch.Tensor) and x.is_floating_point()) or bool(torch.isfinite(x).all())
        y = orig(x, *args, **kwargs)
        state["calls"] += 1
        out = y[0] if isinstance(y, tuple) else y
        if isinstance(out, torch.Tensor) and out.is_floating_point():
            torch.cuda.synchronize()
            if not bool(torch.isfinite(out).all()):
                state["first_bad"] = module.key
                print(f" !! first non-finite output: {module.key} ({type(module).__name__}, depth {depth}); "
                      f"input finite: {x_ok}", flush = True)
                print(f"    output: {describe(out)}", flush = True)
                if isinstance(x, torch.Tensor) and x.is_floating_point():
                    print(f"    input:  {describe(x)}", flush = True)
        return y

    module.forward = forward
    if depth < max_depth:
        for m in module.modules:
            wrap(m, depth + 1, max_depth)


def wrap_stream_recon():
    """Headroom of the CPU-offload stream path's reconstruct linears (MoeCpuHost._dq_linear,
    prefill of the heavy experts of offloaded layers): largest |output| per dtype. fp16
    outputs near FP16_MAX are one prompt away from inf."""
    cls = getattr(_mch, "MoeCpuHost", None)
    if cls is None or not hasattr(cls, "_dq_linear"):
        return
    orig = cls._dq_linear

    def _dq_linear(self, x, *args, **kwargs):
        y = orig(self, x, *args, **kwargs)
        f = y.float()
        fin = torch.isfinite(f)
        recon["calls"] += 1
        recon["inf"] += int((~fin).sum().item())
        if bool(fin.any()):
            m = float(f[fin].abs().max().item())
            key = "max_h" if y.dtype == torch.half else "max_f"
            recon[key] = max(recon[key], m)
        return y

    cls._dq_linear = _dq_linear


def wrap_routing():
    for name in ("routing_std", "routing_std_bias", "routing_ds3", "routing_dots", "routing_sqrtsp",
                 "routing_sqrtsp_hash"):
        orig = getattr(_bsm, name, None)
        if orig is None:
            continue

        def fn(bsz, cfg, y, params, _orig = orig, _name = name):
            sel, w = _orig(bsz, cfg, y, params)
            neg = int((sel < 0).sum().item())
            if neg:
                state["neg_sel"] += 1
                if state["neg_sel"] <= 5:
                    print(f" !! {_name}: {neg} negative expert ids over {bsz} rows "
                          f"(router input finite: {bool(torch.isfinite(y).all())})", flush = True)
            return sel, w

        setattr(_bsm, name, fn)


def main():
    ap = argparse.ArgumentParser()
    model_init.add_args(ap, cache = True, default_cache_size = 32768)
    ap.add_argument("--file", type = str, action = "append", help = "prompt text file (repeatable)")
    ap.add_argument("--tokens", type = int, default = 16000, help = "prompt length, tokens")
    ap.add_argument("--depth", type = int, default = 2, help = "module tree depth to check")
    args = ap.parse_args()

    wrap_routing()
    wrap_stream_recon()
    model, config, cache, tokenizer = model_init.init(args)
    for m in model.modules:
        wrap(m, 0, args.depth)

    files = args.file or [os.path.join(REPO, f) for f in DEFAULT_FILES]
    text = "\n\n".join(open(f, encoding = "utf-8", errors = "replace").read() for f in files)
    ids = tokenizer.encode(text, add_bos = True)
    while ids.shape[-1] < args.tokens:
        ids = torch.cat([ids, ids], dim = -1)
    ids = ids[:, :args.tokens]
    print(f" -- prompt: {ids.shape[-1]} tokens", flush = True)

    generator = Generator(model = model, cache = cache, tokenizer = tokenizer)
    job = Job(input_ids = ids, max_new_tokens = 4, sampler = ArgmaxSampler(), stop_conditions = [])
    generator.enqueue(job)
    error = None
    try:
        while generator.num_remaining_jobs():
            for r in generator.iterate():
                if r.get("stage") == "error":
                    error = r.get("error")
    except Exception as e:
        error = e
    if error is not None:
        print(f" -- generation raised: {type(error).__name__}: {error}", flush = True)

    print(f" -- stream reconstruct: {recon['calls']} linears, {recon['inf']} non-finite values, "
          f"max |fp16 out| {recon['max_h']:.5g} ({100 * recon['max_h'] / FP16_MAX:.1f}% of fp16 max), "
          f"max |fp32 out| {recon['max_f']:.5g}", flush = True)
    print(f" -- {state['calls']} module calls checked, {state['neg_sel']} routing calls with negative ids",
          flush = True)
    if state["first_bad"] is not None or state["neg_sel"] or error is not None:
        print(" !! FAIL", flush = True)
        os._exit(1)
    print(" -- PASS: every checked output finite", flush = True)
    os._exit(0)


if __name__ == "__main__":
    main()
