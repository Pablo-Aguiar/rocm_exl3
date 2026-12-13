"""
Cache edge for a job's response and requeue budget (turboderp b8273e27).

The response is capped at the room the cache leaves past the prompt (one token per step plus the
drafter's speculative window), so a chunked job that writes its way to the end of the cache ends with
max_new_tokens instead of asserting at the requeue that finds no pages left. The final requeue segment
is cut to the cache rather than aligned past it, so a prompt that leaves only part of a chunk is still
accepted. Before the fix an explicit max_new_tokens larger than the cache was kept as is, and the
aligned budget of a late segment asked for pages past the end of the cache.

Upstream's test (tests/generator/test_cache_edge.py) loads a recurrent model through a registry this
tree does not have and uses the hybrid draft window. These cases drive Job.prepare_for_queue() with a
stand-in generator instead, at the same sizes. No GPU or model needed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from types import SimpleNamespace

import pytest
import torch

from exllamav3.generator.job import Job
from exllamav3.constants import PAGE_SIZE

pytestmark = pytest.mark.nogpu

CACHE = 4096
CHUNK = 2048


def stand_in_generator(num_draft_tokens):
    return SimpleNamespace(
        pagetable = SimpleNamespace(max_pages = CACHE // PAGE_SIZE, referenced_pages = {}),
        max_total_tokens = CACHE,
        num_draft_tokens = num_draft_tokens,
        # 1.7.2 sizes the room and requeue window by max(num_draft_tokens, hybrid_draft_tokens)
        # (Generator.__init__); no hybrid drafting here, so both are the drafter's window
        hybrid_draft_tokens = 0,
        max_draft_tokens = num_draft_tokens,
        max_batch_size = 1,
        recurrent_cache = None,
        recurrent_checkpoint_interval = PAGE_SIZE,
        mtp_draft = False,
        padded_vocab_size = 32,
        ngram_match_min = 0,
        ngram_corpus = None,
        model = SimpleNamespace(caps = {}),
    )


def prepared(prompt_len, num_draft_tokens, **kwargs):
    gen = stand_in_generator(num_draft_tokens)
    job = Job(input_ids = torch.ones((1, prompt_len), dtype = torch.long), stop_conditions = [], **kwargs)
    job.prepare_for_queue(gen, 0)
    return job


@pytest.mark.parametrize("draft", [0, 4, 31])
def test_explicit_limit_is_capped_at_the_cache(draft):
    prompt_len = 20
    job = prepared(prompt_len, draft, max_new_tokens = 10 * CACHE, max_rq_tokens = CHUNK)
    assert job.max_new_tokens == CACHE - prompt_len - 1 - draft


@pytest.mark.parametrize("draft", [0, 4, 31])
def test_no_limit_is_the_room_left(draft):
    prompt_len = 20
    job = prepared(prompt_len, draft, max_rq_tokens = CHUNK)
    assert job.max_new_tokens == CACHE - prompt_len - 1 - draft


def test_limit_inside_the_cache_is_kept():
    job = prepared(20, 4, max_new_tokens = 100, max_rq_tokens = CHUNK)
    assert job.max_new_tokens == 100


@pytest.mark.parametrize("draft", [4, 31])
def test_prompt_leaving_part_of_a_chunk_is_accepted(draft):
    # Past the midpoint: the first chunk's aligned budget reaches the end of the cache, where the
    # speculative window does not fit, so the segment is cut instead of the job being refused
    prompt_len = CACHE - 1500
    room = CACHE - prompt_len - 1 - draft
    assert 1 <= room < CHUNK
    job = prepared(prompt_len, draft, max_new_tokens = 10 * CACHE, max_rq_tokens = CHUNK)
    assert job.max_new_tokens == room
    assert prompt_len + job.max_rq_tokens + job.rq_headroom <= CACHE


def test_prompt_with_no_room_still_fails_the_page_check():
    with pytest.raises(AssertionError, match = "cannot be enqueued"):
        prepared(CACHE + PAGE_SIZE, 4, max_new_tokens = 10, max_rq_tokens = CHUNK)
