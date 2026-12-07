"""Tests for RowTable, quantized Embedding (trellis+Hadamard), 128-D NGramEmbedding, and ngram_lock."""

from types import SimpleNamespace
import pytest
import torch
from safetensors.torch import save_file

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.modules.embedding import Embedding, TableEmbedding
from exllamav3.modules.ngram_embedding import NGramEmbedding
from exllamav3.modules.quant.exl3_lib.ngram_codec import (
    GROUP_DIM,
    dequant_rows,
    mul1_codebook,
    pack_rows,
    words_per_row,
)
from exllamav3.rocm_py import ngram_lock

DEV = torch.device("cuda:0")


@pytest.fixture(scope="module", autouse=True)
def _inference_mode():
    with torch.inference_mode():
        yield


def _random_packed(n_rows: int, dim: int, K: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    states = torch.randint(0, 1 << 16, (n_rows, dim), dtype=torch.int64, generator=g)
    scales = (torch.rand((n_rows,), generator=g) * 0.5 + 0.05).half()
    return pack_rows(states, scales, K)


@pytest.mark.parametrize("dim,K", [(128, 8), (128, 6), (160, 5), (256, 6)])
def test_ngram_dequant_arbitrary_dim_matches_reference(dim, K):
    torch.manual_seed(42)
    U = 37
    H = 16
    packed = _random_packed(U, dim, K, seed=dim * 10 + K).to(DEV)
    heads = torch.randint(0, H, (U,), dtype=torch.int32, device=DEV)
    bias = (torch.randn((H, dim), device=DEV) * 0.1).half().contiguous()

    out = torch.empty((U, dim), dtype=torch.half, device=DEV)
    ext.ngram_dequant(packed, K, heads, bias, out, False)

    cb = mul1_codebook(DEV)
    ref = dequant_rows(packed, K, cb, bias=bias.float()[heads.long()]).half()
    assert torch.equal(out, ref), f"max diff {(out.float() - ref.float()).abs().max().item()}"


def test_ngram_dequant_hadamard_rotate_matches_reference():
    torch.manual_seed(7)
    U = 19
    groups = 8
    K = 6
    packed = _random_packed(U * groups, GROUP_DIM, K, seed=99).to(DEV)
    signs = torch.where(torch.rand((groups, GROUP_DIM), device=DEV) > 0.5, 1.0, -1.0).half().contiguous()

    out = torch.empty((U * groups, GROUP_DIM), dtype=torch.half, device=DEV)
    ext.ngram_dequant(packed, K, None, signs, out, True)

    cb = mul1_codebook(DEV)
    ref = dequant_rows(packed, K, cb, signs=signs.repeat(U, 1)).half()
    diff = (out.float() - ref.float()).abs().max().item()
    assert diff <= 2e-3, f"max diff {diff}"


def test_ngram_dequant_clamps_out_of_range_head_ids():
    dim, K, H = 128, 8, 4
    packed = _random_packed(3, dim, K, seed=11).to(DEV)
    bias = torch.arange(H * dim, device=DEV, dtype=torch.float32).view(H, dim).half().contiguous()
    # Out-of-bounds negative and >= H head ids must clamp to [0, H-1] (issue #525)
    bad_heads = torch.tensor([-5, 2, 99], dtype=torch.int32, device=DEV)
    clamped = torch.tensor([0, 2, H - 1], dtype=torch.int32, device=DEV)

    out_bad = torch.empty((3, dim), dtype=torch.half, device=DEV)
    out_ok = torch.empty((3, dim), dtype=torch.half, device=DEV)
    ext.ngram_dequant(packed, K, bad_heads, bias, out_bad, False)
    ext.ngram_dequant(packed, K, clamped, bias, out_ok, False)
    assert torch.equal(out_bad, out_ok)


def test_ngram_embedding_128d_and_ngram_lock(tmp_path):
    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    ngram_size = 3
    heads_per_ngram = 8
    num_heads = (ngram_size - 1) * heads_per_ngram  # 16
    head_dim = 128
    ple_embed_dim = num_heads * head_dim  # 2048
    K = 8
    rows_per_head = 64
    num_rows = num_heads * rows_per_head
    eos = 248044

    packed = _random_packed(num_rows, head_dim, K, seed=123)
    assert packed.shape == (num_rows, words_per_row(K, head_dim))
    head_vocab_sizes = torch.full((num_heads,), rows_per_head, dtype=torch.int64)
    head_offsets = torch.arange(num_heads, dtype=torch.int64) * rows_per_head
    layer_multipliers = torch.tensor([1000003, 1000033, 1000037], dtype=torch.int64)
    head_bias = (torch.randn((num_heads, head_dim)) * 0.05).half()

    save_file(
        {
            f"{key}.shard_0.trellis": packed[: num_rows // 2].contiguous(),
            f"{key}.shard_1.trellis": packed[num_rows // 2 :].contiguous(),
            f"{key}.head_offsets": head_offsets,
            f"{key}.head_vocab_sizes": head_vocab_sizes,
            f"{key}.layer_multipliers": layer_multipliers,
            f"{key}.head_bias": head_bias,
        },
        str(tmp_path / "ngram_embedding.safetensors"),
    )

    history = torch.randint(0, 10000, (2, 2 + 12), dtype=torch.int64)
    history[0, 5] = eos

    outs = {}
    for stream in (True, False):
        stc = SafetensorsCollection(str(tmp_path))
        mod = NGramEmbedding(
            config=SimpleNamespace(stc=stc),
            key=key,
            ngram_size=ngram_size,
            heads_per_ngram=heads_per_ngram,
            ple_embed_dim=ple_embed_dim,
            eos_token_id=eos,
            stream_from_disk=stream,
        )
        mod.load(DEV)
        assert mod.head_dim == 128
        assert mod.K == K
        assert mod.weights_numel() == num_rows * 128

        out = mod.forward(history, {})
        ref = mod.forward_reference(history, {})
        assert out.shape == (2, 12, ple_embed_dim)
        assert torch.equal(out, ref)
        outs[stream] = out.clone()

        if stream:
            with pytest.raises(ngram_lock.NGramLockError):
                ngram_lock.lock_model([mod], max_bytes=4096)
        else:
            report = ngram_lock.lock_model([mod], max_bytes=4096)
            assert report["bytes_locked"] == 4096
            assert report["ranges"] == 1
        mod.unload()
        stc.close()

    assert torch.equal(outs[True], outs[False])


def test_quantized_token_embedding_table(tmp_path):
    key = "model.language_model.embed_tokens"
    vocab = 128
    hidden_size = 2048
    groups = hidden_size // GROUP_DIM  # 8
    K = 6
    words_per_group = words_per_row(K, GROUP_DIM)  # 97

    packed_rings = _random_packed(vocab * groups, GROUP_DIM, K, seed=321)
    trellis = packed_rings.view(vocab, groups * words_per_group).contiguous()
    signs = torch.where(torch.rand((groups, GROUP_DIM)) > 0.5, 1.0, -1.0).half().contiguous()

    save_file(
        {
            f"{key}.trellis": trellis,
            f"{key}.signs": signs,
        },
        str(tmp_path / "model.safetensors"),
    )

    ids = torch.tensor([[0, 5, 127, 5, 42]], dtype=torch.int64)
    cb = mul1_codebook(DEV)
    expected = dequant_rows(
        packed_rings.view(vocab, groups, words_per_group)[ids.view(-1)].reshape(-1, words_per_group).to(DEV),
        K,
        cb,
        signs=signs.to(DEV).repeat(ids.numel(), 1),
    ).half().view(1, 5, hidden_size)

    for stream in (False, True):
        stc = SafetensorsCollection(str(tmp_path))
        cfg = SimpleNamespace(stc=stc, infer_params=SimpleNamespace(embed_stream_from_disk=stream))
        emb = Embedding(config=cfg, key=key, vocab_size=vocab, hidden_size=hidden_size, out_dtype=torch.half)
        emb.load(DEV)
        assert isinstance(emb.embedding, TableEmbedding)
        out = emb.forward(ids, {})
        assert out.shape == (1, 5, hidden_size)
        assert (out.float() - expected.float()).abs().max().item() <= 2e-3
        emb.unload()
        stc.close()


def test_ngram_embedding_rejects_invalid_head_dim():
    with pytest.raises(AssertionError):
        NGramEmbedding(None, "k", ngram_size=3, heads_per_ngram=8, ple_embed_dim=16 * 120, eos_token_id=0)
    with pytest.raises(AssertionError):
        NGramEmbedding(None, "k", ngram_size=3, heads_per_ngram=8, ple_embed_dim=16 * 272, eos_token_id=0)
