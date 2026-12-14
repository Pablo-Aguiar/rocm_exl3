"""
Regression for the split-registry order taken from turboderp 394e4d8b (#573). No GPU or model needed.

With --moe_cpu_split and --mtp, the MTP head shares the main model's config and loads first
(model_init), so its split layer used to land first in infer_params.moe_cpu_swap_modules. The first
entry is the one whose _split_swap_tick counts steps, so the dynamic-placement sweep counted the
head's draft forwards (N per step, none in the verify forward) instead of decode steps.
register_split_module keeps every main-model ("text") module ahead of any draft component, in load
order within each group.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

import pytest

from exllamav3.modules.block_sparse_mlp_cpu import register_split_module

pytestmark = pytest.mark.nogpu


class _IP:
    pass


def _mod(name, comp):
    return SimpleNamespace(name = name, cpu_component = comp)


def test_mtp_head_loaded_first_does_not_lead():
    ip = _IP()
    register_split_module(ip, _mod("mtp.0", "mtp"))
    for i in range(3):
        register_split_module(ip, _mod(f"text.{i}", "text"))
    assert [m.name for m in ip.moe_cpu_swap_modules] == ["text.0", "text.1", "text.2", "mtp.0"]


def test_load_order_kept_within_a_component():
    ip = _IP()
    for name, comp in [("text.0", "text"), ("mtp.0", "mtp"), ("text.1", "text"), ("mtp.1", "mtp")]:
        register_split_module(ip, _mod(name, comp))
    assert [m.name for m in ip.moe_cpu_swap_modules] == ["text.0", "text.1", "mtp.0", "mtp.1"]


def test_draft_components_stay_behind_text():
    ip = _IP()
    register_split_module(ip, _mod("mtp.0", "mtp"))
    register_split_module(ip, _mod("draft.0", "draft"))
    register_split_module(ip, _mod("text.0", "text"))
    assert [m.name for m in ip.moe_cpu_swap_modules] == ["text.0", "mtp.0", "draft.0"]
