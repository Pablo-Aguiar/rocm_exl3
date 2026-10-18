"""
BC sparse attention selection must ignore scores a longer context left in the shared score buffer
(turboderp 03d00429 for QSA, 74d48b7a for single-job MLA/DSA, ef55f38b for the split workspace).

The few-query scoring kernels write only [0, T) of the persistent score static; the eager top-k used
to scan the full static width. With HIP graphs off (the ROCm default) every decode step is eager, so a
shorter context after a longer one selected stale entries and gathered indices past its own context
(GPU memory faults serving Qwen3.8-Flash-Next, docs/changes/local.md L-008 and reviews.md R-005).

Synthetic EXL3 projections (random trellis, which every 16-bit word decodes) drive the real BC C++
launchers. Before each step the whole score buffer is filled with a finite, high value, so any selection
outside [0, T) is caught; the page table covers the whole allocation, so a regression fails an assertion
instead of reading out of bounds. Each case runs in a fresh process with a timeout (HIP graph mode is
read once per process; a GPU fault stays contained in the child).

Adapted from the regression tests written for the same fix in a private copy of turboderp's tree
(2026-10-10), using this tree's loader and module signatures.
"""
import json, os, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import pytest
import torch

CAPACITY = 1024
KEY = "model.layers.0.self_attn"


def _rand_exl3(key, k, n, K, g):
    from exllamav3.modules.quant.exl3_lib.quantize import codebook_mul1_mult
    sc = lambda m: ((torch.rand((m,), generator = g) * 0.2 + 0.9) *
                    torch.where(torch.rand((m,), generator = g) < 0.5, -1.0, 1.0)).half()
    return {
        f"{key}.trellis": torch.randint(0, 65536, (k // 16, n // 16, 16 * K), dtype = torch.int32,
                                        generator = g).to(torch.int16),
        f"{key}.suh": sc(k),
        f"{key}.svh": sc(n),
        f"{key}.mul1": torch.tensor(codebook_mul1_mult, dtype = torch.uint32).view(torch.int),
    }


def _config(tensors, directory):
    """Write the tensors and read them back through the real loader (codebook markers, padding, dtypes)"""
    from types import SimpleNamespace
    from safetensors.torch import save_file
    from exllamav3.loader.safetensors import SafetensorsCollection
    from exllamav3.model.config import InferParams
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(directory, "model.safetensors"))
    return SimpleNamespace(stc = SafetensorsCollection(directory), infer_params = InferParams())


def _build_qsa(directory, device, capacity):
    from exllamav3.modules import Attention
    from exllamav3.modules.qsa_indexer import QSAIndexer
    from exllamav3.cache.qsa import CacheLayer_qsa
    from exllamav3.modules.attention_fn.bc_attn import build_bc_attn
    from exllamav3.util.rope import RopeSettings, RopeStyle
    g = torch.Generator(device = "cpu").manual_seed(31)
    t = {}
    for name, k, n in (("q_proj", 256, 256), ("k_proj", 256, 128), ("v_proj", 256, 128),
                       ("o_proj", 256, 256), ("indexer.index_qk_proj", 256, 256)):
        t.update(_rand_exl3(f"{KEY}.{name}", k, n, 4, g))
    for name in ("q_layernorm", "k_layernorm"):
        t[f"{KEY}.indexer.{name}.weight"] = torch.zeros(128, dtype = torch.half)
    config = _config(t, directory)
    idx = QSAIndexer(config, KEY + ".indexer", 256, 1, 1, 128, 32, 4, 1e-6)
    m = Attention(config, KEY, 0, 256, 128, 2, 1,
                  RopeSettings(head_dim = 128, partial_rotary_factor = 0.5, rope_theta = 10000.0,
                               rope_style = RopeStyle.NEOX),
                  qsa_indexer = idx, key_q = "q_proj", key_k = "k_proj", key_v = "v_proj", key_o = "o_proj")
    m.load(device)
    layer = CacheLayer_qsa(config, m, 0, capacity)
    layer.alloc(device)
    return m, layer, build_bc_attn(m, layer)


def _build_mla(directory, device, pool, capacity):
    from exllamav3.modules import MLAttention
    from exllamav3.cache import CacheLayer_MLA_fp16
    from exllamav3.modules.attention_fn.bc_mla import build_bc_mla
    from exllamav3.util.rope import RopeSettings, RopeStyle
    g = torch.Generator(device = "cpu").manual_seed(41)
    rnd = lambda *shape, s = 0.085: (torch.randn(*shape, generator = g) * s).half()
    # H 4, hidden 256, kv_lora 128, nope 64, rope 128, v_head 64, q_lora 128
    t = {
        f"{KEY}.kv_a_layernorm.weight": (torch.randn(128, generator = g) * 0.1 + 1).half(),
        f"{KEY}.kv_b_proj.weight": rnd(4 * (64 + 64), 128),
        f"{KEY}.q_a_layernorm.weight": (torch.randn(128, generator = g) * 0.1 + 1).half(),
        f"{KEY}.indexer.wk.weight": rnd(128, 256, s = 0.02),
        f"{KEY}.indexer.k_norm.weight": torch.ones(128, dtype = torch.half),
        f"{KEY}.indexer.k_norm.bias": torch.zeros(128, dtype = torch.half),
        f"{KEY}.indexer.weights_proj.weight": rnd(2, 256, s = 0.02),
    }
    for name, k, n in (("q_a_proj", 256, 128), ("q_b_proj", 128, 768), ("kv_a_proj_with_mqa", 256, 256),
                       ("o_proj", 256, 256), ("indexer.wq_b", 128, 256)):
        t.update(_rand_exl3(f"{KEY}.{name}", k, n, 4, g))
    if pool:
        t[f"{KEY}.indexer.index_kpool_compress_ape"] = torch.zeros(pool, 128)
        t[f"{KEY}.indexer.index_kpool_compress_gate"] = torch.zeros(128, 256, dtype = torch.half)
    m = MLAttention(
        config = _config(t, directory), key = KEY, layer_idx = 0, hidden_size = 256,
        num_q_heads = 4, kv_lora_rank = 128, qk_nope_head_dim = 64, qk_rope_head_dim = 128,
        v_head_dim = 64, rope_settings = RopeSettings(head_dim = 128, rope_theta = 10000.0,
                                                      rope_style = RopeStyle.NEOX),
        q_lora_rank = 128, rms_norm_eps = 1e-6, indexer_mode = "full", index_n_heads = 2,
        index_head_dim = 128, index_topk = 32, index_kpool = pool,
    )
    m.load(device)
    layer = CacheLayer_MLA_fp16(None, m, 0, capacity)
    layer.alloc(device)
    return m, layer, build_bc_mla(m, layer)


def scenario(kind, q_len, bsz, capacity = CAPACITY):
    """Run 4 decode-shaped steps with shrinking and growing contexts; return the number of rows checked"""
    from exllamav3.util.tensor import g_tensor_cache
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    pool = 4 if kind in ("qsa", "mla_pool") else 1
    with tempfile.TemporaryDirectory() as directory:
        if kind == "qsa":
            m, layer, bc = _build_qsa(directory, device, capacity)
        else:
            m, layer, bc = _build_mla(directory, device, pool if kind == "mla_pool" else 0, capacity)
        assert bc is not None, "synthetic module must take the BC path"
        if kind == "qsa":
            bc._configure(bsz, q_len, True, 1)
            bc.slot_widths[(bsz, q_len, 1)] = (None, True)
        else:
            bc._configure(bsz, q_len, 1)
            bc.configured.add((bsz, q_len, 1))
        rows = bsz * q_len
        width = capacity // pool
        tag = "bca_qsa_scores" if kind == "qsa" else "bcm_scores"
        scores = g_tensor_cache.get_bucketed(device, rows * width, torch.half, tag).view(rows, width)
        idx_tag = "bca_qsa_pool_idx" if kind == "qsa" else ("bcm_pool_idx" if pool > 1 else "bcm_dsa_idx")
        selected = g_tensor_cache.get_bucketed(device, rows * 32, torch.int32, idx_tag).view(rows, 32)
        bt = torch.arange(capacity // 256, dtype = torch.int32, device = device).repeat(bsz, 1)
        x = torch.randn(bsz, q_len, 256, device = device, dtype = torch.half) * 0.1
        checked = 0
        # Shrink after a longer context, then grow past it, then shrink again
        totals = (384, 160, 700, 200) if capacity == CAPACITY else (384, 160, 45000 * pool, 200)
        for total in totals:
            host = torch.tensor([total - q_len - 32 * b for b in range(bsz)], dtype = torch.int32)
            sl = host.to(device)
            scores.fill_(60000)   # finite, high scores as another context or layer would leave them
            if kind == "qsa":
                out = bc.step(x, sl, bt, int(host[0]), None, None, None, host_seqlens = host)
            else:
                out = bc.step(x, {"_mla_host_seqlens": host.tolist()}, sl, bt, int(host[0]), None, None)
            assert out is not None and torch.isfinite(out).all()
            for r in range(rows):
                bound = (int(host[r // q_len]) + r % q_len + 1) // pool
                got = selected[r]
                got = got[got >= 0].long()
                k = 32 // pool
                assert got.numel() <= k
                assert (got < bound).all(), (kind, total, r, bound, got.tolist())
                ref = scores[r, :bound]
                ref = ref[ref > -float("inf")].float()
                ref = ref.topk(min(k, ref.numel())).values
                actual = scores[r, got].float().sort(descending = True).values
                torch.testing.assert_close(actual, ref, rtol = 0, atol = 0)
                checked += 1
        m.unload()
        return checked


def _run(kind, q_len, bsz, capacity, graphs):
    env = dict(os.environ, EXL3_ROCM_HIP_GRAPHS = graphs, PYTHONPATH = os.pathsep.join(filter(None, [os.path.dirname(HERE), os.environ.get("PYTHONPATH")])))
    r = subprocess.run([sys.executable, os.path.abspath(__file__), kind, str(q_len), str(bsz), str(capacity)],
                       env = env, capture_output = True, text = True, timeout = 300)
    assert r.returncode == 0, f"exit {r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
    return json.loads(r.stdout.strip().splitlines()[-1])["checked"]


@pytest.mark.parametrize("graphs", ["0", "1"])
@pytest.mark.parametrize("kind,bsz", [("qsa", 1), ("mla", 1), ("mla_pool", 1), ("mla", 2)])
@pytest.mark.parametrize("q_len", [1, 3])
def test_bc_selection_bounds(kind, bsz, q_len, graphs):
    assert _run(kind, q_len, bsz, CAPACITY, graphs) == 4 * bsz * q_len


@pytest.mark.parametrize("kind", ["qsa", "mla", "mla_pool"])
def test_split_selection_graph_growth(kind):
    # The eager first call and the capture use short contexts; replay then grows above the 32768-score
    # split threshold, so the split workspace must already exist (ef55f38b)
    capacity = 65536 if kind == "mla" else 262144
    assert _run(kind, 3, 1, capacity, "1") == 12


if __name__ == "__main__":
    kind, q_len, bsz, capacity = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    n = scenario(kind, q_len, bsz, capacity)
    print(json.dumps({"checked": n}), flush = True)
    sys.stdout.flush()
    os._exit(0)   # native teardown segfault after a model load (KNOWN_ISSUES)
