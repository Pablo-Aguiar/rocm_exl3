#!/usr/bin/env python3
"""QSA sparse-decode selection bounds check (Qwen3.8-Flash-Next and other QSA models).

Wraps BCAttn.step so that after every sparse (regime-1) BC decode step it synchronizes and
checks that every selected pooled block id is < t_scan = t_total // compress_ratio. A selection
past t_scan expands to token indices past the sequence, and the gathered attention then reads
block-table entries past the row: garbage pages, Memory access fault / GPU hang. The check
exits non-zero on the first violation, before that gather can fault the device.

The load is the trigger from the field (CarouselAether issue #7): decode a long prompt, then a
shorter, unrelated one, so the shared score buffer holds a longer context's scores past the
new t_scan. An extension without turboderp's C++ top-k bound (03d00429 + 74d48b7a + ef55f38b)
fails on the first short prompt; the rocm_py EXL3_ROCM_QSA_TAIL patch covered that until
2026-10-20 and is retired. On a current build every step must pass.

    rocm_tools/qsa_select_check.py -m <model> -cs 16384 [model_init flags, e.g. -mcl 39 -cq 8,8]

Exits via os._exit(): processes that load a model segfault in native teardown after all work
completes (see RDNA_NOTES.md).
"""

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav3 import model_init, Generator, Job
from exllamav3.generator.sampler import ArgmaxSampler
from exllamav3.modules.attention_fn import bc_attn as _bca
from exllamav3.util.tensor import g_tensor_cache

WORDS = ("sea sand wind wave salt boat port net fish gull lighthouse rock shell tide foam "
         "river stone memory light window street city garden morning evening kernel buffer "
         "pointer thread queue cache page token layer").split()

stats = {"sparse_steps": 0, "checked_rows": 0}


def wrap_step():
    orig = _bca.BCAttn.step

    def step(self, x, cache_seqlens, block_table, position, positions, position_ids, inv_freq,
             causal = True, host_seqlens = None):
        y = orig(self, x, cache_seqlens, block_table, position, positions, position_ids,
                 inv_freq, causal, host_seqlens)
        bsz, q_len = x.shape[0], x.shape[1]
        if (y is None or not self.qsa or host_seqlens is None or bsz != 1 or not causal):
            return y
        t_total = int(host_seqlens.max().item()) + q_len
        if t_total <= self.qsa_threshold:
            return y
        torch.cuda.synchronize(self.device)
        R = q_len
        _, kp_pool, *_ = self._qsa_sparse_geometry(R)
        pool_idx = g_tensor_cache.get_bucketed(self.device, R * kp_pool, torch.int32,
                                               "bca_qsa_pool_idx").view(R, kp_pool)
        sel = pool_idx[:, : self.qsa_idx.block_topk]
        t_scan = t_total // self.qsa_idx.compress_ratio
        bad = int((sel >= t_scan).sum().item())
        stats["sparse_steps"] += 1
        stats["checked_rows"] += R
        if bad:
            top = int(sel.max().item())
            cr = self.qsa_idx.compress_ratio
            print(f" !! FAIL: {bad} selected blocks >= t_scan {t_scan} (t_total {t_total}, q_len {q_len}); "
                  f"max block {top} -> token {top * cr} -> page {top * cr // 256}, "
                  f"block-table width {block_table.shape[1]}", flush = True)
            os._exit(1)
        return y

    _bca.BCAttn.step = step


def run(generator, tokenizer, n_tokens, new_tokens, seed):
    rng = random.Random(seed)
    words = " ".join(rng.choice(WORDS) for _ in range(n_tokens))
    ids = tokenizer.encode("Summarize in one sentence: " + words, add_bos = True)
    ids = ids[:, :n_tokens]
    job = Job(input_ids = ids, max_new_tokens = new_tokens, sampler = ArgmaxSampler(),
              stop_conditions = [])
    generator.enqueue(job)
    while generator.num_remaining_jobs():
        generator.iterate()
    return ids.shape[-1]


def main():
    ap = argparse.ArgumentParser()
    model_init.add_args(ap, cache = True, default_cache_size = 16384)
    ap.add_argument("--long", type = int, default = 6000, help = "first (long) prompt, tokens")
    ap.add_argument("--short", type = int, default = 2600, help = "later (short) prompts, tokens")
    ap.add_argument("--rounds", type = int, default = 3, help = "long -> short rounds")
    ap.add_argument("-n", "--new_tokens", type = int, default = 32)
    args = ap.parse_args()

    wrap_step()
    model, config, cache, tokenizer = model_init.init(args)
    generator = Generator(model = model, cache = cache, tokenizer = tokenizer)

    for r in range(args.rounds):
        for n in (args.long, args.short, args.short - 300):
            got = run(generator, tokenizer, n, args.new_tokens, seed = r * 10 + n)
            print(f" -- round {r}: prompt {got} tokens ok, sparse steps so far {stats['sparse_steps']}",
                  flush = True)

    if stats["sparse_steps"] == 0:
        print(" !! FAIL: no sparse BC step ran (model without QSA, BC attention off, or prompts "
              "below the sparse threshold) -- the check proved nothing", flush = True)
        os._exit(2)
    print(f" -- PASS: {stats['sparse_steps']} sparse steps, {stats['checked_rows']} query rows, "
          f"all selections inside the context", flush = True)
    os._exit(0)


if __name__ == "__main__":
    main()
