"""
Regressions for the Python-side fixes picked from turboderp v1.6.4-v1.6.5. No GPU or model needed:

- dc832daf  sampler/custom.py: the past-ids and torch-seed flags were read off each step before alt()
            simplified it, so an identity step (rep_p 1.0) that became SS_NoOp still made the sampler
            upload the whole context to the device on every token.
- 1407bceb  loader/safetensors.py: list_tensors() looked up prefix + "." in the key trie, so a prefix
            given with its trailing separator ("candidate_selector.", as dflash2.py passed it) matched
            nothing and those tensors were silently left out of a compiled model.

The cache-edge fix (b8273e27) has its own file, test_job_cache_edge_.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
from safetensors.torch import save_file

from exllamav3.generator.sampler.custom import (
    CustomSampler, SS_RepP, SS_PresFreqP, SS_Temperature, SS_Argmax, SS_Sample
)
from exllamav3.loader.safetensors import SafetensorsCollection


# -------------------------------------------------------------------------------------------------
# Sampler flags after simplification (dc832daf)

@pytest.mark.parametrize("steps", [
    [SS_RepP(rep_p = 1.0), SS_Argmax()],
    [SS_RepP(rep_p = 1.15, sustain_range = 0, decay_range = 0), SS_Temperature(1.0), SS_Sample()],
    [SS_PresFreqP(pres_p = 0.0, freq_p = 0.0), SS_Argmax()],
])
def test_identity_steps_need_no_past_ids(steps):
    sampler = CustomSampler(steps)
    assert not sampler.reqs_past_ids


def test_active_penalty_still_needs_past_ids():
    sampler = CustomSampler([SS_RepP(rep_p = 1.15), SS_Argmax()])
    assert sampler.reqs_past_ids


# -------------------------------------------------------------------------------------------------
# list_tensors() with a trailing separator (1407bceb)

@pytest.fixture(scope = "module")
def collection(tmp_path_factory):
    d = tmp_path_factory.mktemp("stc")
    save_file({
        "candidate_selector.codebook": torch.zeros(4, 2),
        "candidate_selector.proj.weight": torch.zeros(2, 2),
        "model.norm.weight": torch.zeros(2),
    }, str(d / "model.safetensors"))
    return SafetensorsCollection(str(d))


@pytest.mark.parametrize("prefix", ["candidate_selector", "candidate_selector."])
def test_list_tensors_prefix_separator(collection, prefix):
    assert sorted(collection.list_tensors(prefix = prefix)) == \
        ["candidate_selector.codebook", "candidate_selector.proj.weight"]


def test_list_tensors_exact_key(collection):
    assert list(collection.list_tensors(prefix = "model.norm.weight")) == ["model.norm.weight"]
