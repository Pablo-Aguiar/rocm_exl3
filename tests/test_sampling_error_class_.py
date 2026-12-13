"""
Which sampling exceptions Generator.iterate_gen contains to one job (PLAN F5). Ordinary exceptions
from a filter, sampler or stop-string step are job-local; device errors, non-finite logits and
BaseExceptions stay fatal for the generator. tests/test_sampling_containment_cpu_.py drives
iterate_gen itself with stub jobs; the model-level behaviour is checked by
rocm_tools/sampling_containment_check.py. No GPU or model needed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from asyncio import CancelledError

import pytest
import torch

from exllamav3.generator.generator import Generator, _is_job_local_error
from exllamav3.generator.job import NonFiniteLogits

pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("error", [
    ValueError("bad grammar state"), IndexError("index 1000000000 is out of bounds"), KeyError("x"),
    AssertionError(), RuntimeError("Sampling logic error"), torch.OutOfMemoryError("out of memory"),
])
def test_job_local(error):
    assert _is_job_local_error(error)


@pytest.mark.parametrize("error", [
    RuntimeError("HIP error: an illegal memory access was encountered"),
    RuntimeError("CUDA error: device-side assert triggered"),
    RuntimeError("hipErrorLaunchFailure"),
    RuntimeError("cudaErrorIllegalAddress"),
    RuntimeError("an illegal instruction was encountered"),
    NonFiniteLogits("Job 0 (serial 1) produced 3 non-finite logits"),
    KeyboardInterrupt(), CancelledError(), SystemExit(1),
])
def test_fatal(error):
    assert not _is_job_local_error(error)


def test_accelerator_error_is_fatal():
    cls = getattr(torch, "AcceleratorError", None)
    if cls is None:
        pytest.skip("torch has no AcceleratorError")
    assert not _is_job_local_error(cls.__new__(cls))


def test_contain_records_once_and_reraises_fatal():
    gen = Generator.__new__(Generator)
    failed = {}
    job = object()
    first, second = ValueError("first"), ValueError("second")
    gen._contain_sampling_error(job, first, failed)
    gen._contain_sampling_error(job, second, failed)
    assert failed == {id(job): (job, first)}
    fatal = RuntimeError("HIP error: injected")
    with pytest.raises(RuntimeError) as caught:
        gen._contain_sampling_error(job, fatal, failed)
    assert caught.value is fatal
