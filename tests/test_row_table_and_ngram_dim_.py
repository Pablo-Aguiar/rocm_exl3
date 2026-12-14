"""Tests for RowTable, quantized Embedding (trellis+Hadamard), 128-D NGramEmbedding, and host mlock."""

import sys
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
from exllamav3.modules.row_table import RowTable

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

        if sys.platform != "win32":
            from exllamav3.util.memory import prepare_host_lock
            if stream:
                rt_bad = RowTable.find(stc, key, "trellis")
                with pytest.raises(AssertionError):
                    rt_bad.open(stc, stream_from_disk=True, lock=True)
            else:
                try:
                    prepare_host_lock(packed.numel() * packed.element_size(), "test")
                    can_lock = True
                except RuntimeError:
                    can_lock = False
                if can_lock:
                    stc_lock = SafetensorsCollection(str(tmp_path))
                    cfg_lock = SimpleNamespace(
                        stc=stc_lock,
                        infer_params=SimpleNamespace(ngram_stream_from_disk=False, ngram_lock=True),
                    )
                    mod_lock = NGramEmbedding(
                        config=cfg_lock,
                        key=key,
                        ngram_size=ngram_size,
                        heads_per_ngram=heads_per_ngram,
                        ple_embed_dim=ple_embed_dim,
                        eos_token_id=eos,
                        stream_from_disk=False,
                    )
                    mod_lock.load(DEV)
                    try:
                        assert mod_lock.table._locked
                        assert torch.equal(mod_lock.forward(history, {}), ref)
                    finally:
                        table_ref = mod_lock.table
                        mod_lock.unload()
                        assert not table_ref._locked
                        stc_lock.close()
        mod.unload()
        stc.close()

    assert torch.equal(outs[True], outs[False])


@pytest.mark.skipif(sys.platform == "win32", reason="mlock is Linux-only")
def test_row_table_lock_validates_limit_before_loading(monkeypatch, tmp_path):
    from exllamav3.util import memory

    key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    num_heads, head_dim, K, rows_per_head = 16, 128, 8, 8
    packed = _random_packed(num_heads * rows_per_head, head_dim, K, seed=77)
    save_file(
        {
            f"{key}.trellis": packed,
            f"{key}.head_offsets": torch.arange(num_heads, dtype=torch.int64) * rows_per_head,
            f"{key}.head_vocab_sizes": torch.full((num_heads,), rows_per_head, dtype=torch.int64),
            f"{key}.layer_multipliers": torch.tensor([1000003, 1000033, 1000037], dtype=torch.int64),
            f"{key}.head_bias": torch.zeros((num_heads, head_dim), dtype=torch.half),
        },
        str(tmp_path / "ngram_embedding.safetensors"),
    )
    stc = SafetensorsCollection(str(tmp_path))
    loaded = []
    real_get = stc.get_tensor
    monkeypatch.setattr(stc, "get_tensor", lambda *a, **k: loaded.append(a[0]) or real_get(*a, **k))
    monkeypatch.setattr(memory, "prepare_host_lock", lambda nbytes, what: (_ for _ in ()).throw(RuntimeError("memlock too low")))
    try:
        rt = RowTable.find(stc, key, "trellis")
        with pytest.raises(RuntimeError, match="memlock too low"):
            rt.open(stc, stream_from_disk=False, lock=True)
        assert loaded == [] and rt._locked == []
    finally:
        stc.close()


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


def test_quantized_token_embedding_empty_and_mixed_multimodal(tmp_path):
    """Mixed multimodal batch where one sequence has only image tokens (U == 0 standard ids)."""
    from exllamav3.tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX

    key = "model.language_model.embed_tokens"
    vocab, hidden_size, K = 32, 2048, 6
    groups = hidden_size // GROUP_DIM
    words_per_group = words_per_row(K, GROUP_DIM)
    packed_rings = _random_packed(vocab * groups, GROUP_DIM, K, seed=444)
    trellis = packed_rings.view(vocab, groups * words_per_group).contiguous()
    signs = torch.ones((groups, GROUP_DIM), dtype=torch.half)
    save_file({f"{key}.trellis": trellis, f"{key}.signs": signs}, str(tmp_path / "model.safetensors"))

    stc = SafetensorsCollection(str(tmp_path))
    cfg = SimpleNamespace(stc=stc, infer_params=SimpleNamespace(embed_stream_from_disk=False))
    emb = Embedding(config=cfg, key=key, vocab_size=vocab, hidden_size=hidden_size, out_dtype=torch.half)
    emb.load(DEV)
    try:
        empty = emb.embedding.forward(torch.empty((0,), dtype=torch.int64))
        assert empty.shape == (0, hidden_size) and empty.device == DEV

        mm_emb = SimpleNamespace(
            first_index=FIRST_MM_EMBEDDING_INDEX,
            mm_length=3,
            embeddings=torch.randn((3, hidden_size), dtype=torch.half, device=DEV),
            deepstack_embeddings=None,
        )
        # Row 0: normal text; Row 1: all multimodal tokens (0 standard ids)
        ids = torch.tensor(
            [
                [1, 2, 3],
                [FIRST_MM_EMBEDDING_INDEX, FIRST_MM_EMBEDDING_INDEX + 1, FIRST_MM_EMBEDDING_INDEX + 2],
            ],
            dtype=torch.int64,
        )
        out = emb.forward(ids, {"indexed_embeddings": [mm_emb]}, out_dtype=torch.half)
        assert out.shape == (2, 3, hidden_size)
        assert torch.equal(out[1], mm_emb.embeddings)
    finally:
        emb.unload()
        stc.close()


def test_row_table_and_ngram_validation(tmp_path):
    # Mismatched shard widths in RAM mode must be rejected (no silent broadcast copy_)
    key = "bad.table"
    save_file(
        {
            f"{key}.shard_0.trellis": torch.zeros((4, 65), dtype=torch.int16),
            f"{key}.shard_1.trellis": torch.zeros((4, 1), dtype=torch.int16),
        },
        str(tmp_path / "bad_shards.safetensors"),
    )
    stc = SafetensorsCollection(str(tmp_path))
    try:
        rt = RowTable.find(stc, key, "trellis")
        with pytest.raises(AssertionError):
            rt.open(stc, stream_from_disk=False)
    finally:
        stc.close()

    # Zero head_vocab_size must be rejected cleanly before % 0
    ids = torch.zeros((1, 4), dtype=torch.int64)
    mult = torch.tensor([1, 2, 3], dtype=torch.int64)
    offs = torch.arange(16, dtype=torch.int64) * 10
    bad_sizes = torch.ones(16, dtype=torch.int64)
    bad_sizes[3] = 0
    with pytest.raises(RuntimeError, match="empty hash table"):
        ext.ngram_hash_cpu(
            ids, 2, mult, offs, bad_sizes, 8, 0,
            torch.empty(32, dtype=torch.int64),
            torch.empty(32, dtype=torch.int64),
            torch.empty(32, dtype=torch.int32),
        )

    # ngram_dequant rejects empty aux rows, wrong aux width, and non-multiple-of-16 dim
    packed = _random_packed(2, 128, 8, seed=1).to(DEV)
    out = torch.empty((2, 128), dtype=torch.half, device=DEV)
    with pytest.raises(RuntimeError, match="aux is empty"):
        ext.ngram_dequant(packed, 8, None, torch.empty((0, 128), dtype=torch.half, device=DEV), out, False)
    with pytest.raises(RuntimeError, match="aux shape"):
        ext.ngram_dequant(packed, 8, None, torch.empty((4, 64), dtype=torch.half, device=DEV), out, False)
    with pytest.raises(RuntimeError, match="shapes|bad K/words"):
        ext.ngram_dequant(packed, 8, None, None, torch.empty((2, 120), dtype=torch.half, device=DEV), False)


def test_batched_sampling_failure_does_not_crash_prefetch_tokens():
    """Regression test: a failing job (sampled=None) in a batch must not break prefetch_tokens in iterate_gen."""
    from exllamav3.generator.generator import Generator

    prefetched = []

    class FakeModel:
        caps = {}
        loaded_tp = False
        config = SimpleNamespace(infer_params=SimpleNamespace(), moe_cpu_hosts={})

        def get_cache_layers(self):
            return []

        def forward(self, input_ids, params):
            return torch.zeros((input_ids.shape[0], 1, 8), dtype=torch.float, device=DEV)

        def prefetch_tokens(self, ids):
            prefetched.append(list(ids))

    class FakeIds:
        def __init__(self, tok: int):
            self.tensor = torch.tensor([1, tok], dtype=torch.long)

        def __len__(self):
            return int(self.tensor.numel())

    class FakeSeq:
        def __init__(self, serial: int):
            self.kv_position = 1
            self.sequence_ids = FakeIds(10 + serial)
            self.block_index_tensor = torch.zeros((1, 1), dtype=torch.int32)
            self.allocated_pages = [
                SimpleNamespace(
                    page_index=0,
                    phash=None,
                    kv_position=1,
                    ref_count=1,
                    sequence=torch.zeros(256, dtype=torch.long),
                    can_revert=False,
                )
            ]

    class FakeJob:
        def __init__(self, serial: int, fail: bool):
            self.serial_number = serial
            self.identifier = f"job-{serial}"
            self.fail = fail
            self.sequences = [FakeSeq(serial)]
            self.alt_rope_offset = 0
            self.time_first_token = 1.0
            self.embeddings = []
            self.new_tokens = 1
            self.filters = []
            self.filter_futures = []
            self.logit_masks = []
            self.checkpoint_rewound = False
            self.deallocated = False
            self.received = []

        def is_prefill_done(self):
            return True

        def get_max_seq_len(self):
            return 1

        def get_input_ids_list(self, draft_tokens, row_idx, add_to_cache=True):
            return [torch.tensor([[10 + self.serial_number]], dtype=torch.long)]

        def prepare_logit_mask(self):
            pass

        def prepare_sampling_past_ids(self):
            pass

        def receive_logits(self, logits):
            if self.fail:
                raise ValueError("bad sampler")
            return (torch.tensor([[42]], dtype=torch.long, device=DEV), None, None, None)

        def receive_sample(self, logits, next_token, *_args):
            self.received.append(next_token.item())
            return False, next_token, False

        def deallocate_pages(self):
            self.deallocated = True

    j_fail = FakeJob(serial=1, fail=True)
    j_ok = FakeJob(serial=2, fail=False)

    gen = Generator.__new__(Generator)
    gen.model = FakeModel()
    gen.draft_model = None
    gen.cache = None
    gen.draft_cache = None
    gen.recurrent_cache = None
    gen.active_jobs = [j_fail, j_ok]
    gen.pending_jobs = []
    gen.sample_pinned = None
    gen.staging_buffers = {}
    gen.stage_arenas = {}
    gen.stage_devices = []
    gen.target_recurrent = False
    gen.draft_recurrent = False
    gen.prev_ids = 0
    gen.sparse_head = None
    gen.num_draft_tokens = 0
    gen.enable_ngram_draft = False
    gen.dynamic_draft_size = False
    gen.calibrator = None
    gen.draft_calibrator = None
    gen._draft_conf_round = None
    gen.dflash_draft = False
    gen.mtp_draft = False
    gen.last_gen_bsz = 0

    results = []
    gen.iterate_gen(results)

    assert prefetched == [[42]]
    assert j_ok.received == [42]
    assert j_fail.deallocated is True
    assert j_ok in gen.active_jobs and j_fail not in gen.active_jobs
    assert any(r.get("stage") == "error" and r.get("job") is j_fail for r in results)
