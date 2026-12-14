#!/usr/bin/env python3
"""The exllamav3 API the server uses, checked against the INSTALLED library (no mocks, no GPU, no
model): python test_library_contract.py

Each check binds the exact keyword arguments the server passes to the library's real signatures, or
builds the real objects on the CPU, so a renamed or removed parameter fails here instead of on the
first request. What needs a model (tokenizer, chat templates) is in test_tokenizer_real.py; what
needs a GPU (generation, caches, vision) is only covered by the live checks (TEST_REPORT.md).

Two checks read the library's source (result-dict keys, AsyncGenerator.error) because those only
exist at run time inside a generation; they are marked as such."""

import inspect
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
from exllamav3 import AsyncGenerator, AsyncJob, Generator, Job, Model, Config, Tokenizer, model_init
from exllamav3.constants import PAGE_SIZE
from exllamav3.generator import async_generator as AG
from exllamav3.generator import job as J
# The server builds its custom sampler stack from these classes: importing them is the check
from exllamav3.generator.sampler import (  # noqa: F401
    ComboSampler, CustomSampler, SS_LogitBias, SS_RepP, SS_PresFreqP, SS_Argmax,
    SS_Temperature, SS_MinP, SS_TopK, SS_TopP, SS_XTC, SS_AdaptiveP, SS_Sample,
)
from exllamav3.generator.sampler.custom import SS_Base, SS, SamplingState, SS_NoOp  # noqa: F401
from exllamav3.tokenizer.mm_embedding import MMEmbedding, FIRST_MM_EMBEDDING_INDEX
import compat
import server as S


def bind(fn, **kwargs):
    """Bind keyword arguments to fn's real signature (TypeError if one is not accepted)"""
    inspect.signature(fn).bind_partial(**kwargs)


def served_args(extra = ()):
    return S.build_parser().parse_args(["-m", "/modelo", *extra])


def test_page_size():
    assert isinstance(PAGE_SIZE, int) and PAGE_SIZE > 0


def test_generator_takes_the_servers_arguments():
    """lifespan() builds AsyncGenerator(**these); AsyncGenerator forwards them to Generator"""
    a = served_args()
    kwargs = dict(
        model = None, cache = None, tokenizer = None, draft_model = None, draft_cache = None,
        num_draft_tokens = a.num_draft_tokens, ngram_match_min = a.ngram_match_min,
        ngram_corpus = getattr(a, "ngram_corpus", None), dynamic_draft_tokens = a.dynamic_draft,
        draft_confidence = a.draft_confidence, max_chunk_size = a.prefill_chunk_size,
        cpu_cache_size = int(a.cpu_cache_size * 1024 ** 3),
        recurrent_cache_size = int(a.recurrent_cache_size * 1024 ** 3),
        **compat.optional_generator_kwargs(a, Generator),
    )
    bind(Generator.__init__, self = None, **kwargs)
    # AsyncGenerator forwards *args/**kwargs to Generator
    src = inspect.getsource(AG.AsyncGenerator.__init__)
    assert "Generator(" in src and "**kwargs" in src


def test_warmup_generator_and_jobs():
    a = served_args()
    bind(Generator.__init__, self = None, model = None, cache = None, tokenizer = None,
         draft_model = None, draft_cache = None, num_draft_tokens = a.num_draft_tokens,
         max_chunk_size = a.prefill_chunk_size)
    for name in ("enqueue", "iterate", "num_remaining_jobs"):
        assert callable(getattr(Generator, name)), name


def test_job_takes_make_job_arguments():
    """make_job() passes these to AsyncJob, which forwards them to Job"""
    bind(Job.__init__, self = None, input_ids = None, embeddings = None, max_new_tokens = 1,
         stop_conditions = [], sampler = None, seed = None, banned_strings = [],
         decode_special_tokens = True, stop_on_loop = False, identifier = 0)
    assert "Job(" in inspect.getsource(AG.AsyncJob.__init__)


def test_job_counters_the_server_reads():
    """sampled_tokens() / forced_pending() read these on a live job; build a real Job on the CPU"""
    job = Job(input_ids = torch.tensor([[1, 2, 3]], dtype = torch.long), max_new_tokens = 4)
    assert isinstance(job.new_tokens, int)
    assert hasattr(job, "forced_ids") and hasattr(job, "forced_index")
    assert hasattr(job, "rq_new_tokens") or "rq_new_tokens" in inspect.getsource(J.Job)
    assert S.sampled_tokens(job) is not None
    assert S.forced_pending(job) is not None
    assert callable(job.constrain_output_now)


def test_async_job_and_generator_methods():
    assert inspect.iscoroutinefunction(AsyncJob.cancel)
    assert callable(AsyncJob.constrain_output_now)
    assert inspect.iscoroutinefunction(AsyncGenerator.close)
    assert hasattr(AsyncJob, "__aiter__")


def test_source_level_generator_error_latch():
    """(source-level) /health reads AsyncGenerator.error, set when the shared loop dies"""
    assert "self.error" in inspect.getsource(AG.AsyncGenerator)


def test_source_level_result_keys():
    """(source-level) the result-dict keys the server reads are produced by Job"""
    src = inspect.getsource(J)
    for key in ("eos", "eos_reason", "eos_triggering_token_str", "text", "token_ids", "new_tokens",
                "prompt_tokens", "cached_tokens", "time_prefill", "time_generate",
                "accepted_draft_tokens", "rejected_draft_tokens"):
        assert f'"{key}"' in src, key
    for reason in ("max_new_tokens",):
        assert f'"{reason}"' in src, reason


def test_samplers_build_from_cli_defaults():
    """make_sampler() with the parsed CLI defaults and request overrides builds real sampler objects
    (ComboSampler path, and the custom stack for XTC); DRY needs a tokenizer (test_tokenizer_real)"""
    S.state.args = served_args()
    try:
        s = S.make_sampler(S.SamplingFields())
        assert isinstance(s, ComboSampler)
        s = S.make_sampler(S.SamplingFields(temperature = 0.7, top_k = 40, top_p = 0.9, min_p = 0.05,
                                            repetition_penalty = 1.1, logit_bias = {"5": -100.0}))
        assert isinstance(s, ComboSampler)
        s = S.make_sampler(S.SamplingFields(temperature = 0.0, xtc_probability = 0.5, xtc_threshold = 0.1))
        assert isinstance(s, CustomSampler)
        S.state.args.adaptive_target = 0.5
        s = S.make_sampler(S.SamplingFields(xtc_probability = 0.5, xtc_threshold = 0.1))
        assert isinstance(s, CustomSampler)
    finally:
        S.state.args = None


def test_dry_sampler_base_classes():
    """dry_sampler.SS_DRY subclasses the library's custom-sampler step API"""
    import dry_sampler as D
    assert issubclass(D.SS_DRY, SS_Base)
    # The step hooks SS_DRY overrides must exist on the library's base class (an override of a
    # hook the library no longer calls would silently never run)
    for name in ("run", "alt", "reqs_past_ids"):
        assert callable(getattr(SS_Base, name, None)), name
    # States and SamplingState fields SS_DRY.run reads and writes
    assert hasattr(SS, "INIT") and hasattr(SS, "LOGITS")
    src = inspect.getsource(SamplingState)
    for field in ("state", "in_logits", "logits", "past_ids", "bsz", "dim"):
        assert field in src, field


def test_model_init_entry_points():
    params = inspect.signature(model_init.add_args).parameters
    for p in ("cache", "add_sampling_args", "add_draft_model_args", "default_cache_size",
              "default_autosplit_max_batch_size"):
        assert p in params, p
    assert "args" in inspect.signature(model_init.init).parameters


def test_tokenizer_methods():
    for name in ("encode", "decode", "hf_chat_template", "hf_render_chat_template", "single_id",
                 "get_id_to_piece_list", "from_config"):
        assert callable(getattr(Tokenizer, name, None)), name
    bind(Tokenizer.encode, self = None, text = "", add_bos = False, encode_special_tokens = True,
         embeddings = [])
    bind(Tokenizer.decode, self = None, ids = None, decode_special_tokens = True)
    # The server passes template variables (tools, enable_thinking, reasoning_effort,
    # continue_final_message) as **kwargs
    for fn in (Tokenizer.hf_chat_template, Tokenizer.hf_render_chat_template):
        kinds = [p.kind for p in inspect.signature(fn).parameters.values()]
        assert inspect.Parameter.VAR_KEYWORD in kinds, fn


def test_config_and_model_for_vision_and_probe():
    bind(Config.from_directory, directory = "/modelo", layer_map = None)
    assert callable(getattr(Config, "read_cfg", None))
    bind(Model.from_config, config = None, component = "vision")
    assert callable(getattr(Model, "load", None))
    # get_image_embeddings belongs to each architecture's vision class (Config.model_classes["vision"]);
    # test_tokenizer_real.py checks it on a real checkpoint


def test_mm_embedding_fields():
    src = inspect.getsource(MMEmbedding)
    for name in ("text_alias", "mm_length", "metadata"):
        assert name in src, name
    assert isinstance(FIRST_MM_EMBEDDING_INDEX, int)


def test_moe_cpu_core_order_is_optional():
    """default_moe_cpu_threads() uses ext.exl3_moe_cpu_core_order when the extension has it"""
    from exllamav3.ext import exllamav3_ext as ext
    fn = getattr(ext, "exl3_moe_cpu_core_order", None)
    if fn is not None:
        order, n_physical = fn()
        assert isinstance(n_physical, int) and len(order) >= n_physical


def test_props_library_fields():
    """/props on this library: rocm_patches is null unless the library has rocm_py"""
    from fastapi.testclient import TestClient
    from types import SimpleNamespace
    saved = S.state.model_name, S.state.args
    S.state.model_name = "teste"
    S.state.args = SimpleNamespace(model_dir = "/modelo", autosplit_max_batch_size = 4,
                                   ngram_ram = False, ngram_lock = False)
    try:
        p = TestClient(S.app).get("/props").json()
    finally:
        S.state.model_name, S.state.args = saved
    if compat.rocm_py() is None:
        assert p["rocm_patches"] is None, p["rocm_patches"]
    assert "exllamav3" in p["library"] and torch.__version__ in p["library"]
    assert p["ngram_locked_bytes"] == 0 and p["ngram_table"] == "disk"
    # -ngl handled by the library (turboderp): no server-side lock report, the flag still decides
    S.state.model_name = "teste"
    S.state.args = SimpleNamespace(model_dir = "/modelo", autosplit_max_batch_size = 4,
                                   ngram_ram = False, ngram_lock = True)
    try:
        p = TestClient(S.app).get("/props").json()
    finally:
        S.state.model_name, S.state.args = saved
    assert p["ngram_table"] == "ram_locked" and p["ngram_locked_bytes"] is None, p


if __name__ == "__main__":
    print(f"library: {compat.library_description()}")
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
