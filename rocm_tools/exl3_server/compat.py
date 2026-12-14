"""
What the installed exllamav3 provides, for the parts of the server that differ between libraries.

The server runs on turboderp's exllamav3 (v1.6.7 and later, CUDA or ROCm) and on the ROCm fork
Pablo-Aguiar/rocm_exl3. Everything else the server uses is the same public API in both (see
test_library_contract.py). The differences handled here are few and concrete:

- the fork's `exllamav3.rocm_py` (ROCm patch report, the n-gram table lock) does not exist upstream;
- turboderp's model_init declares -ngl/--ngram_lock itself from v1.6.7, the fork's does not;
- newer Generators take arguments older ones do not (disk cache, hybrid drafting, sparse draft head);
- the switch for CUDA/HIP graphs is EXL3_GRAPHS upstream and EXL3_ROCM_HIP_GRAPHS on the fork;
- the tokenizer's long-input cuts are unchecked up to v1.6.7 (see guard_long_input_cuts).

Each check looks for the feature itself, never at a version number.
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import sys

import torch


def rocm_py():
    """The fork's exllamav3.rocm_py module, or None on a library without it"""
    try:
        return importlib.import_module("exllamav3.rocm_py")
    except ImportError:
        return None


def rocm_patch_status() -> dict | None:
    """The fork's ROCm patch report (active, strict, applied, failed), or None: off ROCm, or on a
    library without rocm_py (turboderp's has no Python patch layer to report). A failure of the
    report itself is returned as {"error": ...}, not raised."""
    mod = rocm_py()
    if mod is None:
        return None
    try:
        if not mod.is_rocm() or not hasattr(mod, "status"):
            return None
        return mod.status()
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def ngram_lock_helper():
    """The fork's server-side n-gram lock (rocm_py.ngram_lock: preflight, lock, report), or None
    when the library has none; turboderp's library locks the table itself (--ngram_lock in
    model_init, Config.infer_params.ngram_lock)"""
    try:
        return importlib.import_module("exllamav3.rocm_py.ngram_lock")
    except ImportError:
        return None


def has_option(parser: argparse.ArgumentParser, option: str) -> bool:
    """Whether an option string is already declared on the parser (by model_init.add_args)"""
    return any(option in action.option_strings for action in parser._actions)


# Generator arguments that come from model_init flags of the same name, on newer libraries only.
# Each maps the keyword to its value from the parsed args; it is passed only when this library's
# Generator takes it AND the flag exists, so a newer flag never reaches an older Generator.
_OPTIONAL_GENERATOR_ARGS = {
    "hybrid_draft_tokens": lambda a: a.hybrid_draft_tokens,
    "sparse_draft_head": lambda a: a.sparse_draft_head,
    "disk_cache_dir": lambda a: a.disk_cache_dir,
    "disk_cache_size": lambda a: int(a.disk_cache_size * 1024 ** 3),
}


def generator_parameters(generator_cls) -> set[str]:
    """Keyword parameters of a Generator class's __init__ (AsyncGenerator forwards to Generator)"""
    return set(inspect.signature(generator_cls.__init__).parameters)


def optional_generator_kwargs(args: argparse.Namespace, generator_cls, disk_cache: bool = True) -> dict:
    """The optional Generator arguments this library supports, from the parsed flags. disk_cache =
    False leaves out the disk tier (for throwaway Generators such as the startup warmup)"""
    accepted = generator_parameters(generator_cls)
    out = {}
    for kw, value in _OPTIONAL_GENERATOR_ARGS.items():
        if not disk_cache and kw.startswith("disk_cache"):
            continue
        if kw in accepted and hasattr(args, kw):
            out[kw] = value(args)
    return out


def graphs_note() -> str | None:
    """One line on CUDA/HIP graph capture for the startup log, or None on CUDA (where graphs are
    the library's normal fast path and need no note). Which variable applies depends on the
    library: the fork reads EXL3_ROCM_HIP_GRAPHS, turboderp's EXL3_GRAPHS; both leave graphs off
    on ROCm unless set to 1."""
    if not torch.version.hip:
        return None
    var = "EXL3_ROCM_HIP_GRAPHS" if rocm_py() is not None else "EXL3_GRAPHS"
    if os.environ.get(var) == "1":
        return f"HIP graphs ON ({var}=1)"
    return f"HIP graphs off ({var}=1 turns them on)"


def guard_long_input_cuts(module = None) -> str | None:
    """Make long prompts tokenize as the whole text does, on a library whose long-input path can
    change the ids. Returns a line for the startup log when it changes something, else None.

    Up to v1.6.7 Tokenizer.encode cuts inputs of _CHUNK_MIN_CHARS (32768) characters or more at
    newline runs (_split_chunks) and encodes the pieces as one parallel batch. A cut after the
    "\n" of "\n    \n" (an indented blank line, one token to the Qwen tokenizers) gives other
    ids than the whole text, and the cuts move as a conversation grows, so the next turn misses
    the prefix cache from the first bad cut on (measured on Qwen3.8-27B: 7955 of 32697 tokens
    reused). turboderp's dev checks every cut against the tokenizer (_cut_positions, upstream
    51040b65 + 641c26f8); a library with that is left alone. On one without it, the threshold is
    raised past any prompt, so encode takes its single-pass path: correct by construction, about
    0.1 s more per 128k-token prompt (single-threaded), small next to its prefill."""
    if module is None:
        try:
            module = importlib.import_module("exllamav3.tokenizer.tokenizer")
        except ImportError:
            return None
    if hasattr(module, "_cut_positions") or not hasattr(module, "_split_chunks") \
            or not hasattr(module, "_CHUNK_MIN_CHARS"):
        return None
    module._CHUNK_MIN_CHARS = sys.maxsize
    return "tokenizer: long prompts encoded in one pass (this library's parallel cuts can change the ids)"


def library_description() -> str:
    """exllamav3 version and backend, for the startup log and /props"""
    try:
        from importlib.metadata import version
        v = version("exllamav3")
    except Exception:
        v = "unknown version"
    backend = f"ROCm/HIP {torch.version.hip}" if torch.version.hip else \
              f"CUDA {torch.version.cuda}" if torch.version.cuda else "no GPU backend in torch"
    fork = " (rocm_exl3 fork)" if "+rocmexl3." in v or rocm_py() is not None else ""
    return f"exllamav3 {v}{fork}, torch {torch.__version__}, {backend}"
