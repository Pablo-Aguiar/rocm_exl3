#!/usr/bin/env python3
"""The server's command line against the INSTALLED exllamav3 (no mocks). No GPU or model needed:
python test_cli.py

model_init.add_args comes from the library, so the server's own flags can collide with flags a new
release adds (v1.6.7 added -ngl, which the server also declared: the server did not start). These
tests build the real parser, parse real command lines and check that every args.<name> the server
reads exists after parsing."""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as S

HERE = Path(__file__).resolve().parent

# The command line served daily on the reference machine (Qwen3.8-27B / Flash-Next), plus -ngl
SERVED = ["-m", "/modelo", "-vision", "-cs", "128000", "-pcs", "1024", "-cq", "6", "-ambs", "1",
          "-mcl", "41", "-mtp", "-ndt", "2", "-dds", "-webui_tools", "all,exec_shell_command",
          "-webui_tools_root", "/tmp/raiz"]


def test_parser_builds_without_conflicts():
    S.build_parser()


def test_served_command_line_parses():
    a = S.build_parser().parse_args(SERVED)
    assert a.model_dir == "/modelo" and a.cache_size == 128000 and a.prefill_chunk_size == 1024
    assert a.cache_quant == "6" and a.autosplit_max_batch_size == 1 and a.moe_cpu_offload == 41
    assert a.mtp and a.num_draft_tokens == 2 and a.dynamic_draft and a.vision
    assert a.webui_tools == "all,exec_shell_command" and a.webui_tools_root == "/tmp/raiz"


def test_defaults_the_server_relies_on():
    a = S.build_parser().parse_args(["-m", "/modelo"])
    assert a.cache_size is None          # resolved to the model's max context in main()
    assert a.chunk_size is None          # follows -pcs (load_chunk_size)
    assert a.port == 3953 and a.webui_port == 3954 and a.host == "127.0.0.1"
    assert a.autosplit_max_batch_size == 4
    assert a.ngram_lock is False


def test_ngram_lock_flag_exactly_once():
    p = S.build_parser()
    owners = [act for act in p._actions if "-ngl" in act.option_strings]
    assert len(owners) == 1, owners
    a = p.parse_args(["-m", "/modelo", "-ngl"])
    assert a.ngram_lock is True
    assert isinstance(a.ngram_lock_by_library, bool)


def test_every_args_attribute_the_server_reads_exists():
    """Every args.<name> / a.<name> in server.py and compat.py must exist after parsing, or that
    code path raises AttributeError at run time (only on the request or load that reaches it)"""
    src = (HERE / "server.py").read_text() + (HERE / "compat.py").read_text()
    names = set(re.findall(r"\b(?:args|a)\.([a-z_][a-z0-9_]*)\b", src))
    # compat reads the optional generator flags only after checking hasattr
    optional = {"hybrid_draft_tokens", "sparse_draft_head", "disk_cache_dir", "disk_cache_size"}
    a = S.build_parser().parse_args(["-m", "/modelo"])
    missing = sorted(n for n in names - optional if not hasattr(a, n))
    assert not missing, f"args attributes read by the server but not defined by the parser: {missing}"


def test_optional_generator_flags_reach_a_generator_that_takes_them():
    """On a library whose model_init has the flags, the Generator must take them too, and the
    server must pass them (they used to be parsed and silently dropped)"""
    import compat
    from exllamav3 import Generator
    a = S.build_parser().parse_args(["-m", "/modelo"])
    kw = compat.optional_generator_kwargs(a, Generator)
    accepted = compat.generator_parameters(Generator)
    for name in ("hybrid_draft_tokens", "sparse_draft_head", "disk_cache_dir", "disk_cache_size"):
        if hasattr(a, name) and name in accepted:
            assert name in kw, name
        else:
            assert name not in kw, name


def test_warmup_never_gets_the_disk_cache_tier():
    import compat
    from exllamav3 import Generator
    a = S.build_parser().parse_args(["-m", "/modelo", *(["-dcd", "/tmp/x"] if hasattr(
        S.build_parser().parse_args(["-m", "/m"]), "disk_cache_dir") else [])])
    kw = compat.optional_generator_kwargs(a, Generator, disk_cache = False)
    assert not any(k.startswith("disk_cache") for k in kw), kw


def test_token_budget_counts_the_whole_draft_window():
    """The job reserves the larger of the MTP/draft window and the hybrid window (max_draft_tokens)
    where the Generator has it; older Generators only have num_draft_tokens"""
    from types import SimpleNamespace as NS
    saved = S.state.generator, S.state.context_length, S.state.args
    try:
        S.state.context_length, S.state.args = 4096, NS(max_response_tokens = None)
        S.state.generator = NS(generator = NS(num_draft_tokens = 2, max_draft_tokens = 16))
        assert S.token_budget(1000, None) == 4096 - 1000 - 1 - 16
        S.state.generator = NS(generator = NS(num_draft_tokens = 2))
        assert S.token_budget(1000, None) == 4096 - 1000 - 1 - 2
        assert S.token_budget(1000, 10) == 10
    finally:
        S.state.generator, S.state.context_length, S.state.args = saved


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
