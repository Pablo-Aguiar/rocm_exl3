#!/usr/bin/env python3
"""MoE decode route against the dense per-expert path, layer by layer, on real hidden states.

On ROCm, rocm_py replaces upstream's BC_BlockSparseMLP.run_bszN (the fused bsz 1..8 decode
kernels) with the v1.4.4 per-token exl3_mgemm route. That route covers what upstream's
quantized fast paths cover (support_quant_paths: no per-expert biases, silu/gelu or gateless
relu2, unpadded dims). gpt-oss has all three exceptions and decoded through the route to
garbage whose degree followed the allocator layout (L-035): coherent-looking at a 4096-token
load chunk (relative error 1.8 on one layer), word salad at 1024 (38). This check catches that
class of bug on any MoE model:

  1. a short greedy generation records every GPU MoE layer's decode inputs (bsz 1);
  2. each layer replays them at bsz 1, 2 and 3 through its normal forward (the decode route,
     or the dense path where the route does not apply) and through the dense per-expert path
     (bc and support_quant_paths off, the path upstream runs for gpt-oss at every other batch
     size);
  3. the relative error must stay under --tol (fp16 arithmetic differences only).

    rocm_tools/moe_decode_route_check.py -m <model> -cs 8192 [model_init flags, e.g. -mcl 26]

Layers whose experts all run on the CPU (-mcl) are skipped: the route is a GPU path. Exits
nonzero on a failure, via os._exit() (native teardown can segfault after a model load, see
RDNA_NOTES.md).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav3 import model_init, Generator, Job
from exllamav3.generator.sampler import ArgmaxSampler
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP


def gpu_moe_layers(model):
    out = []

    def walk(m):
        if isinstance(m, BlockSparseMLP) and getattr(m, "bc", None) is not None:
            out.append(m)
        for s in getattr(m, "modules", []):
            walk(s)

    for m in model.modules:
        walk(m)
    return out


def main():
    ap = argparse.ArgumentParser(description = __doc__.split("\n")[0])
    model_init.add_args(ap, cache = True)
    ap.add_argument("--tol", type = float, default = 0.02, help = "Max relative error (default 0.02)")
    ap.add_argument("--steps", type = int, default = 4, help = "Decode steps to record (default 4)")
    args = ap.parse_args()
    model, config, cache, tok = model_init.init(args, progress = False)[:4]
    layers = gpu_moe_layers(model)
    if not layers:
        print(" -- no GPU MoE layer with a decode route (dense model, or every layer on the CPU)")
        os._exit(0)

    # 1. Record decode inputs
    inputs = {m.key: [] for m in layers}
    orig_forward = BlockSparseMLP.forward

    def recording_forward(self, x, params, *a, **k):
        if self.key in inputs and x.dim() == 3 and x.shape[0] * x.shape[1] == 1:
            inputs[self.key].append(x.detach().clone())
        return orig_forward(self, x, params, *a, **k)

    BlockSparseMLP.forward = recording_forward
    try:
        ids = tok.hf_chat_template([{"role": "user", "content": "Explain in three sentences why the sky is blue."}],
                                   add_generation_prompt = True)
        gen = Generator(model = model, cache = cache, tokenizer = tok, max_batch_size = 1)
        gen.enqueue(Job(input_ids = ids, max_new_tokens = args.steps + 1, sampler = ArgmaxSampler(), stop_conditions = []))
        while gen.num_remaining_jobs():
            gen.iterate()
    finally:
        BlockSparseMLP.forward = orig_forward

    # 2-3. Replay
    fails = 0
    with torch.inference_mode():
        for m in layers:
            xs = inputs[m.key]
            if len(xs) < 3:
                print(f" !! {m.key}: only {len(xs)} decode inputs recorded, skipped")
                continue
            route = "mgemm route" if getattr(m, "support_quant_paths", False) else "dense (route does not apply)"
            for bsz in (1, 2, 3):
                x = torch.cat(xs[:bsz], dim = 1)
                try:
                    y = orig_forward(m, x.clone(), {}).float().clone()
                except RuntimeError as e:
                    fails += 1
                    print(f" FAIL {m.key} bsz {bsz} ({route}): {str(e).splitlines()[0]}")
                    continue
                bc, sqp = m.bc, m.support_quant_paths
                m.bc, m.support_quant_paths = None, False
                try:
                    ref = orig_forward(m, x.clone(), {}).float().clone()
                finally:
                    m.bc, m.support_quant_paths = bc, sqp
                err = ((y - ref).norm() / ref.norm().clamp_min(1e-6)).item()
                ok = err <= args.tol and bool(torch.isfinite(y).all())
                fails += not ok
                print(f" {'ok' if ok else 'FAIL'} {m.key} bsz {bsz} ({route}): rel err {err:.2e}")

    print(f" -- {len(layers)} GPU MoE layers, {fails} failure(s)")
    sys.stdout.flush()
    os._exit(1 if fails else 0)


if __name__ == "__main__":
    main()
