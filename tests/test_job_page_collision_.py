"""Regression test for 933d91dd in Job.hash_page without upstream's pipelined prefill."""

from types import SimpleNamespace
import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.job import Job
from exllamav3.generator.pagetable import tensor_hash_checksum

pytestmark = pytest.mark.nogpu


class _FakeCache:
    def __init__(self):
        self.copies = []

    def copy_page(self, dst_cache, from_page: int, to_page: int, num_tokens: int):
        assert dst_cache is self
        self.copies.append((from_page, to_page, num_tokens))


class _FakePage:
    def __init__(self, page_index: int, kv_position: int, phash: bytes):
        self.page_index = page_index
        self.kv_position = kv_position
        self.phash = phash
        self.prev_hash = None
        self.can_revert = True
        self.access_serial = 7
        self.sequence = torch.zeros((1, PAGE_SIZE), dtype=torch.long)
        self.refs = 1

    def sub_ref(self):
        self.refs -= 1

    def add_ref(self, serial):
        self.refs += 1
        self.access_serial = serial

    def update_hash(self, new_hash):
        self.phash = new_hash


def test_hash_page_collides_with_pending_prefill_page():
    page_ids = torch.arange(PAGE_SIZE, dtype=torch.long).unsqueeze(0)
    prev_page = _FakePage(page_index=1, kv_position=PAGE_SIZE, phash=b"\x01" * 16)
    last_hash = prev_page.phash
    target_hash = tensor_hash_checksum(page_ids, last_hash)

    gen_page = _FakePage(page_index=3, kv_position=PAGE_SIZE, phash=b"\x00" * 16)
    pending_page = _FakePage(page_index=9, kv_position=0, phash=target_hash)

    main_cache = _FakeCache()
    draft_cache = _FakeCache()
    rebuilt = []

    seq = SimpleNamespace(
        allocated_pages=[prev_page, gen_page],
        sequence_ids=SimpleNamespace(
            torch_slice=lambda a, b: page_ids if (a, b) == (PAGE_SIZE, 2 * PAGE_SIZE) else None
        ),
        build_block_index_tensor=lambda: rebuilt.append(True),
    )

    job = Job.__new__(Job)
    job.pagetable = SimpleNamespace(
        referenced_pages={target_hash: pending_page},
        unreferenced_pages={},
    )
    job.generator = SimpleNamespace(
        recurrent_cache=None,
        cache=main_cache,
        draft_cache=draft_cache,
        # 1.7.2: completing a pending page flushes the prefill pipeline first (Job.pipeline_flush);
        # no pipeline here, as on a single-device generator
        pipeline=None,
    )

    job.hash_completed_page(seq, 1)

    assert main_cache.copies == [(3, 9, PAGE_SIZE)]
    assert draft_cache.copies == [(3, 9, PAGE_SIZE)]
    assert torch.equal(pending_page.sequence, page_ids)
    assert pending_page.prev_hash == last_hash
    assert pending_page.kv_position == PAGE_SIZE
    assert pending_page.can_revert is False
    assert gen_page.refs == 0
    assert pending_page.refs == 2
    assert seq.allocated_pages[1] is pending_page
    assert rebuilt == [True]
