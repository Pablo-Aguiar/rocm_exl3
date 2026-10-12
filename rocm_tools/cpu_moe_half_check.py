#!/usr/bin/env python3
"""CPU MoE expert kernel (cpu/moe_mul1.cpp, the -mcl / -mcs path) at integer and half-integer rates
against a GPU reference.

Half-integer EXL3 rates (1.5 / 2.5 / 3.5 bpw, mul1 codebook) store 16 * K + 8 uint16 per tile.
Before turboderp's c42ff71 the CPU offload derived K as tile_width // 16, so a 3.5 bpw trellis
(tile 56) ran as K = 3 and the experts decoded to garbage without any error (see
rocm_patches/UPSTREAM_BACKPORTS.md). This checks the backport end to end on random experts:

  1. trellis_rate() maps tile widths to rates (24 / 40 / 56 -> 1.5 / 2.5 / 3.5)
  2. ext.exl3_moe_cpu_forward on a gated SiLU layer (4 experts, 1..4 tokens each), native and
     band-swizzled layouts, vs LinearEXL3 reconstruct + fp32 matmul on the GPU per expert

The CPU kernels quantize activations to int8, so a correct rate agrees to ~1.5% row error; a
wrong tile stride or state extraction gives order one. Integer K 2 / 3 / 4 run as controls.
Exits nonzero on a failure.

    python rocm_tools/cpu_moe_half_check.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3 import LinearEXL3
from exllamav3.modules.quant.exl3_lib.quantize import codebook_mul1_mult
from exllamav3.modules.block_sparse_mlp_cpu import trellis_rate

dev = "cuda:0"
E, H, I = 4, 512, 256
SEL = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3]   # expert e gets e + 1 tokens
TOL = 0.04
mul1 = torch.tensor(codebook_mul1_mult, dtype = torch.uint32).view(torch.int)
fails = 0


def report(name, ok, detail):
    global fails
    print(f"  {'ok  ' if ok else 'FAIL'} {name}: {detail}")
    if not ok:
        fails += 1


def trellis(k, n, K, g):
    return torch.randint(-32768, 32767, (k // 16, n // 16, int(16 * K)), dtype = torch.int16, generator = g)


def scale(n, g, base):
    # Real EXL3 suh / svh: random signs times ~base
    s = torch.randint(0, 2, (n,), generator = g).float() * 2 - 1
    return (s * (base + 0.1 * base * torch.randn(n, generator = g))).half().contiguous()


def swizzled(t):
    # Band-contiguous layout the AVX-512 tiers read: tile (kt, nt) at group nt / 8, then kt, then nt % 8
    tk, tn, ps = t.shape
    return t.view(tk, tn // 8, 8, ps).permute(1, 0, 2, 3).contiguous().view(tk, tn, ps)


def ref_linear(x, t, suh, svh, K):
    k, n = t.shape[0] * 16, t.shape[1] * 16
    lin = LinearEXL3(None, k, n, suh = suh.to(dev), svh = svh.to(dev), trellis = t.to(dev), mul1 = mul1, key = "ref")
    assert lin.K == K, (lin.K, K)
    return lin.forward(x.view(1, -1, k), {"reconstruct": True}, out_dtype = torch.float).view(-1, n)


widths = {w: trellis_rate(w) for w in (16, 24, 40, 48, 56, 64, 128, 20, 72, 136)}
expect = {16: 1, 24: 1.5, 40: 2.5, 48: 3, 56: 3.5, 64: 4, 128: 8, 20: None, 72: None, 136: None}
report("trellis_rate", widths == expect, str(widths))

for K in (1.5, 2, 2.5, 3, 3.5, 4):
    g = torch.Generator().manual_seed(int(K * 10))
    ex = {p: [] for p in "gud"}
    for _ in range(E):
        for p, (k, n) in (("g", (H, I)), ("u", (H, I)), ("d", (I, H))):
            ex[p].append((trellis(k, n, K, g), scale(k, g, 0.015), scale(n, g, 1.0)))
    T = len(SEL)
    x = (torch.randn((T, H), generator = g) * 0.5).half()
    sel = torch.tensor(SEL, dtype = torch.int64).view(T, 1)
    w = (torch.rand((T, 1), generator = g) * 0.5 + 0.5).half()

    ref = torch.zeros((T, H), dtype = torch.float, device = dev)
    for e in range(E):
        tk = (sel[:, 0] == e).nonzero().flatten()
        xe = x[tk].to(dev)
        a = (torch.nn.functional.silu(ref_linear(xe, *ex["g"][e], K)) * ref_linear(xe, *ex["u"][e], K)).half()
        ref[tk.to(dev)] = ref_linear(a, *ex["d"][e], K) * w[tk].float().to(dev)

    for swz in (0, 1):
        pack = swizzled if swz else (lambda t: t.contiguous())
        lists = []
        for p in "gud":
            lists += [[pack(t[0]) for t in ex[p]], [t[1] for t in ex[p]], [t[2] for t in ex[p]]]
        h = ext.exl3_moe_cpu_make_layer(*lists, [], [], [], 0, 0.0, swz)
        out = torch.zeros((T, H), dtype = torch.float32)
        ext.exl3_moe_cpu_forward(h, x.contiguous(), sel.contiguous(), w.contiguous(), out, 4)
        ext.exl3_moe_cpu_free_layer(h)
        err = ((out.to(dev) - ref).norm(dim = 1) / ref.norm(dim = 1)).max().item()
        report(f"K = {K:<3} {'swizzled' if swz else 'native  '} vs GPU reconstruct", err < TOL,
               f"max row rel err {err:.4f}")

print("CPU MOE HALF CHECK " + ("PASS" if not fails else f"FAIL ({fails})"))
sys.stdout.flush()
os._exit(1 if fails else 0)
