"""
CPU unit tests for terminal string matching in Job.receive_sample() (AUD-22) and for banned strings over
characters split across tokens (AUD-24).

Reaching max_new_tokens or completing a Filter (eos_after_completed=True) must never emit a stop string, its
trailing suffix or a complete banned string on the final token; special stop tokens keep precedence and the final
token never starts a resampling loop. A banned match that ends on a split UTF-8 character rewinds the whole
character, from its first piece, so no fragment is left behind as U+FFFD; a legitimate U+FFFD is kept, but the
checkpoint never moves past held text with a complete or partial banned string in it. Text, IDs, probs, counters,
filter state, checkpoints and pages stay coherent with the tokens kept, and the text a checkpoint restores is the
decode of its tokens.
"""

from __future__ import annotations

import pytest
import torch

from exllamav3.constants import PAGE_SIZE
from exllamav3.generator.filter import Filter
from exllamav3.generator.job import Job
from exllamav3.generator.pagetable import PageTable, is_content_hash

pytestmark = pytest.mark.nogpu


class _StubCache:
    def __init__(self, max_pages: int = 8):
        self.max_num_tokens = max_pages * PAGE_SIZE
        self.num_pages = max_pages

    def copy_page(self, dst_cache, src_page: int, dst_page: int, num_tokens: int):
        pass


class _StubModel:
    def __init__(self):
        self.caps = {}
        self.output_device = "cpu"
        self.loaded_tp = False

    def prefill(self, input_ids: torch.Tensor, params: dict):
        pass

    def forward(self, input_ids: torch.Tensor, params: dict):
        pass


class _ByteVocabTokenizer:
    """Byte-level stand-in tokenizer matching Tokenizer.get_id_to_piece_list() and decode()."""

    def __init__(self, vocab: list[tuple[bytes, bool]]):
        self._vocab = list(vocab)
        self._pieces_plain = [
            "" if is_special else raw.decode("utf-8", errors = "replace")
            for raw, is_special in self._vocab
        ]
        self._pieces_special = [
            raw.decode("utf-8", errors = "replace")
            for raw, _ in self._vocab
        ]

    def get_id_to_piece_list(self, decode_special_tokens: bool = False) -> list[str]:
        return self._pieces_special if decode_special_tokens else self._pieces_plain

    def _decode_row(self, seq: list[int], decode_special_tokens: bool) -> str:
        chunks = []
        for tid in seq:
            raw, is_special = self._vocab[tid]
            if is_special and not decode_special_tokens:
                continue
            chunks.append(raw)
        return b"".join(chunks).decode("utf-8", errors = "replace")

    def decode(self, ids: torch.Tensor, decode_special_tokens: bool = False):
        if ids.dim() > 1:
            return [
                self._decode_row(ids[i].tolist(), decode_special_tokens)
                for i in range(ids.shape[0])
            ]
        return self._decode_row(ids.tolist(), decode_special_tokens)


class _CountdownFilter(Filter):
    """Minimal deterministic Filter that completes after `target_steps` accepted tokens."""

    def __init__(self, tokenizer, target_steps: int, eos_after_completed: bool = True):
        super().__init__(
            tokenizer = tokenizer,
            trigger_token = None,
            prefix_str = None,
            eos_after_completed = eos_after_completed,
        )
        self.target_steps = target_steps
        self.count = 0

    def reset(self):
        self.count = 0

    def accept_token(self, token: int):
        self.count += 1

    def is_completed(self) -> bool:
        return self.count >= self.target_steps

    def get_next_logit_mask(self) -> torch.Tensor:
        return torch.zeros((1, self.vocab_size), dtype = torch.half)

    def use_background_worker(self) -> bool:
        return False


class _FakeRecurrentState:
    def __init__(self):
        self.freed = False
        self.rewound = False

    def free(self):
        self.freed = True

    def can_rewind_to(self, target: int) -> bool:
        return False

    def rewind_to(self, target: int):
        self.rewound = True


class _FakeRecurrentCache:
    def __init__(self):
        self.recycled = []

    def recycle(self, stash: dict):
        self.recycled.append(stash)

    def rekey(self, old_hash: bytes, new_hash: bytes):
        pass

    def get_stashed(self, phash: bytes):
        return None


class _StubGenerator:
    """Lightweight CPU Generator stand-in driving real Job + PageTable + Filter."""

    def __init__(self, vocab: list[tuple[bytes, bool]], max_pages: int = 8):
        self.cache = _StubCache(max_pages)
        self.model = _StubModel()
        self.tokenizer = _ByteVocabTokenizer(vocab)
        self.draft_model = None
        self.draft_cache = None
        self.dflash_draft = False
        self.mtp_draft = False
        self.pipeline = None
        self.max_chunk_size = 2048
        self.max_total_tokens = max_pages * PAGE_SIZE
        self.max_draft_tokens = 0
        self.max_batch_size = 8
        self.padded_vocab_size = ((len(vocab) + 31) // 32) * 32
        self.ngram_match_min = 0
        self.hybrid_draft_tokens = 0
        self.ngram_corpus = None
        self.prev_ids = 0
        self.recurrent_cache = None
        self.recurrent_checkpoint_interval = PAGE_SIZE
        self.pagetable = PageTable(self, self.cache)
        self._serial = 0

    def start_job(
        self,
        *,
        prompt_len: int = 2,
        max_new_tokens: int = 4,
        stop_conditions = None,
        banned_strings = None,
        decode_special_tokens: bool = False,
        return_probs: bool = False,
        return_top_tokens: int = 0,
        return_logits: bool = False,
        filters = None,
    ) -> Job:
        self._serial += 1
        input_ids = torch.zeros((1, prompt_len), dtype = torch.long)
        job = Job(
            input_ids = input_ids,
            max_new_tokens = max_new_tokens,
            stop_conditions = stop_conditions,
            banned_strings = banned_strings,
            decode_special_tokens = decode_special_tokens,
            return_probs = return_probs,
            return_top_tokens = return_top_tokens,
            return_logits = return_logits,
            filters = filters,
        )
        job.prepare_for_queue(self, self._serial)
        job.activate()
        job.allocate_pages()
        while not job.is_prefill_done():
            job.prefill([])
        if job.time_first_prefill is None:
            job.time_first_prefill = job.time_enqueue
        if job.time_first_token is None:
            job.time_first_token = job.time_first_prefill
        return job

    def step(
        self,
        job: Job,
        token_id: int,
        *,
        prob: float = 0.75,
        top_k_tokens: list[int] | None = None,
        top_k_probs: list[float] | None = None,
        logits: torch.Tensor | None = None,
    ):
        seq = job.sequences[0]
        assert job.is_prefill_done()
        pos = seq.kv_position
        page = seq.allocated_pages[pos // PAGE_SIZE]
        assert page.ref_count == 1
        tok_in = int(seq.sequence_ids.torch_slice(pos, pos + 1).item())
        page.sequence[0, page.kv_position] = tok_in
        page.kv_position += 1
        page.can_revert = False

        next_token = torch.tensor([[token_id]], dtype = torch.long)
        next_prob = torch.tensor([[prob]], dtype = torch.float) if job.return_probs else None
        if job.return_top_tokens > 0:
            k = job.return_top_tokens
            kt = top_k_tokens if top_k_tokens is not None else [token_id] + [0] * (k - 1)
            kp = top_k_probs if top_k_probs is not None else [prob] + [0.0] * (k - 1)
            next_k_tokens = torch.tensor([[kt]], dtype = torch.long)
            next_k_probs = torch.tensor([[kp]], dtype = torch.float)
        else:
            next_k_tokens = None
            next_k_probs = None
        if job.return_logits:
            logits_t = logits if logits is not None else torch.full(
                (1, 1, self.padded_vocab_size), float(token_id), dtype = torch.float
            )
        else:
            logits_t = None

        results = []
        eos, sampled_token, rq = job.receive_sample(
            logits = logits_t,
            next_token = next_token,
            next_k_tokens = next_k_tokens,
            next_k_probs = next_k_probs,
            next_prob = next_prob,
            results = results,
        )
        assert len(results) == 1
        return eos, sampled_token, rq, results[0]


def _make_vocab_and_gen(pieces: dict[str, bytes | tuple[bytes, bool]], max_pages: int = 8):
    vocab: list[tuple[bytes, bool]] = [(b"P", False)]
    ids: dict[str, int] = {"P": 0}
    for name, spec in pieces.items():
        if isinstance(spec, tuple):
            raw, is_special = spec
        else:
            raw, is_special = spec, False
        ids[name] = len(vocab)
        vocab.append((raw, is_special))
    return _StubGenerator(vocab, max_pages = max_pages), ids


def _gen_pieces(pieces: list[bytes], **extra):
    """Generator whose vocabulary has the given pieces (ids returned in order) plus named extra tokens"""
    gen, tok = _make_vocab_and_gen({f"_{i}": p for i, p in enumerate(pieces)} | extra)
    return gen, tok, [tok[f"_{i}"] for i in range(len(pieces))]


def _split(char: str, cuts: list[int]) -> list[bytes]:
    raw = char.encode("utf-8")
    bounds = [0] + cuts + [len(raw)]
    return [raw[a:b] for a, b in zip(bounds, bounds[1:])]


END = ["max_new_tokens", "end_filter"]


def _start(gen, end: str, n: int, **kwargs):
    """Start a job whose n-th generated token is terminal, by max_new_tokens or by a completing filter"""
    if end == "max_new_tokens":
        return gen.start_job(max_new_tokens = n, **kwargs), None
    flt = _CountdownFilter(gen.tokenizer, target_steps = n, eos_after_completed = True)
    return gen.start_job(max_new_tokens = n + 8, filters = [flt], **kwargs), flt


def _feed(gen, job, *steps) -> list[dict]:
    """Feed token ids (or (id, prob) pairs); every step but the last must leave the job running"""
    events = []
    for i, s in enumerate(steps):
        token_id, prob = s if isinstance(s, tuple) else (s, 0.75)
        eos, _, rq, r = gen.step(job, token_id, prob = prob)
        assert eos == r["eos"] and rq == bool(r.get("requeue"))
        assert i == len(steps) - 1 or not eos
        events.append(r)
    return events


def _collect_stream(events: list[dict]):
    text = "".join(e.get("text", "") for e in events)
    tids = [e["token_ids"] for e in events if "token_ids" in e]
    probs = [e["token_probs"] for e in events if "token_probs" in e]
    all_ids = torch.cat(tids, dim = -1)[0].tolist() if tids else []
    all_probs = torch.cat(probs, dim = -1)[0].tolist() if probs else []
    return text, all_ids, all_probs


def _check_kept(gen, job, events, text, ids, probs = None, held = ""):
    """The stream so far is the text the kept tokens decode to, and the sequence holds exactly those tokens"""
    s_text, s_ids, s_probs = _collect_stream(events)
    assert s_text == text and s_ids == ids
    if probs is not None:
        assert s_probs == pytest.approx(probs)
    decoded = gen.tokenizer.decode(torch.tensor(ids, dtype = torch.long), job.decode_special_tokens)
    assert decoded == text + held
    assert job.new_tokens == len(ids)
    seq = job.sequences[0]
    assert len(seq.sequence_ids) == len(seq.input_ids) + len(ids)


def _check_end(gen, job, events, reason, text, ids, probs = None, held = None, suppressed = None):
    """Last event ends the job; suppressed is (text, ids) of a terminal banned-string suppression"""
    r = events[-1]
    assert r["eos"] and r["eos_reason"] == reason and "requeue" not in r
    assert r["full_completion"] == text
    assert r.get("held", {}).get("text") == held
    _check_kept(gen, job, events, text, ids, probs, held or "")
    assert r["new_tokens"] == len(ids)
    if suppressed is None:
        assert "suppressed_text" not in r
    else:
        assert (r["suppressed_text"], r["suppressed_tokens"].tolist()) == (suppressed[0], [suppressed[1]])
    assert job.checkpoint is None and job.checkpoint_rewound is False


def _check_rewound(job, r, suppressed, ids, explored, emitted = ""):
    """A non-terminal banned match: suppressed and rewound, the checkpoint left in place for the resample"""
    assert not r["eos"] and r.get("text", "") == emitted
    assert (r["suppressed_text"], r["suppressed_tokens"].tolist()) == (suppressed, [ids])
    assert job.checkpoint_rewound is True
    assert job.checkpoint["offset"] == 0 and job.checkpoint["explored_tokens"] == explored
    job.checkpoint_rewound = False   # the generator clears it once it has abandoned the window


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("end", END)
def test_control_terminal_token_without_match(end):
    gen, tok = _make_vocab_and_gen({"hi": b"hi ", "ok": b"ok"})
    job, _ = _start(
        gen, end, 2,
        stop_conditions = ["STOP"],
        banned_strings = ["secret"],
        return_probs = True,
        return_top_tokens = 2,
        return_logits = True,
    )
    events = _feed(gen, job, (tok["hi"], 0.8), (tok["ok"], 0.6))
    assert events[0]["text"] == "hi "
    _check_end(gen, job, events, end, "hi ok", [tok["hi"], tok["ok"]], probs = [0.8, 0.6])
    assert events[-1]["top_k_tokens"].shape == (1, 1, 2)
    assert events[-1]["logits"].shape == (1, 1, gen.padded_vocab_size)


def test_control_non_terminal_banned_rewind_still_resamples():
    gen, tok = _make_vocab_and_gen({"bad": b"bad", "ok": b"ok", "end": b"!"})
    job = gen.start_job(max_new_tokens = 2, banned_strings = ["bad"], return_probs = True)
    (r1,) = _feed(gen, job, tok["bad"])
    _check_rewound(job, r1, "bad", [tok["bad"]], explored = [tok["bad"]])
    assert job.new_tokens == 0

    events = _feed(gen, job, (tok["ok"], 0.8), (tok["end"], 0.5))
    _check_end(gen, job, events, "max_new_tokens", "ok!", [tok["ok"], tok["end"]], probs = [0.8, 0.5])


# ---------------------------------------------------------------------------
# Stop strings on the terminal token
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("end", END)
@pytest.mark.parametrize("pieces, stop, text, held", [
    ([b"STOP"], "STOP", "", "STOP"),
    ([b"ok<|end|>trailing"], "<|end|>", "ok", "<|end|>trailing"),
    ([b"hi ", b"ST", b"OPtail"], "STOP", "hi ", "STOPtail"),
    ([b"ok<|im", b"_end|>extra"], "<|im_end|>", "ok", "<|im_end|>extra"),
    ([b"ok ", b"STOPtail"], "STOP", "ok ", "STOPtail"),
])
def test_stop_string_and_suffix_on_terminal_token(end, pieces, stop, text, held):
    gen, _, ids = _gen_pieces(pieces)
    job, _ = _start(gen, end, len(ids), stop_conditions = [stop], return_probs = True)
    probs = [0.9 - 0.1 * i for i in range(len(ids))]
    events = _feed(gen, job, *zip(ids, probs))
    _check_end(gen, job, events, "stop_string", text, ids, probs = probs, held = held)
    assert events[-1]["eos_triggering_string"] == stop


@pytest.mark.parametrize("end", END)
def test_partial_stop_prefix_on_terminal_token_is_released(end):
    gen, tok = _make_vocab_and_gen({"hi": b"hi ", "st": b"ST"})
    job, _ = _start(gen, end, 2, stop_conditions = ["STOP"], return_probs = True)
    events = _feed(gen, job, (tok["hi"], 0.9), (tok["st"], 0.5))
    _check_end(gen, job, events, end, "hi ST", [tok["hi"], tok["st"]], probs = [0.9, 0.5])


def test_partial_stop_prefix_masking_shorter_full_stop_on_terminal_token():
    # partial_strings_match("ab", ["abc", "b"]) returns -2 because partial "abc" starts at 0 < full "b" at 1.
    # On the terminal token no further token can complete "abc", so complete "b" must still stop and not leak.
    gen, tok = _make_vocab_and_gen({"ab": b"ab"})
    job = gen.start_job(max_new_tokens = 1, stop_conditions = ["abc", "b"])
    events = _feed(gen, job, tok["ab"])
    _check_end(gen, job, events, "stop_string", "a", [tok["ab"]], held = "b")
    assert events[-1]["eos_triggering_string"] == "b"


# ---------------------------------------------------------------------------
# Special stop-token precedence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("end", END)
def test_stop_token_precedence_on_terminal_token(end):
    gen, tok = _make_vocab_and_gen({"eos": (b"<|im_end|>", True)})
    job, _ = _start(
        gen, end, 1,
        stop_conditions = [tok["eos"], "<|im_end|>"],
        decode_special_tokens = True,
        return_probs = True,
    )
    (r,) = _feed(gen, job, (tok["eos"], 0.95))
    assert r["eos"] and r["eos_reason"] == "stop_token"
    assert r["eos_triggering_token_id"] == tok["eos"]
    assert r["eos_triggering_token_str"] == "<|im_end|>"
    assert "text" not in r and "token_ids" not in r
    assert r["full_completion"] == ""
    assert r["held"]["text"] == "<|im_end|>"
    assert r["held"]["token_ids"].tolist() == [[tok["eos"]]]
    assert r["held"]["token_probs"][0].tolist() == pytest.approx([0.95])


def test_decoded_special_stop_string_when_id_not_in_stop_tokens():
    gen, tok = _make_vocab_and_gen({"eos": (b"<|im_end|>", True)})
    job = gen.start_job(max_new_tokens = 1, stop_conditions = ["<|im_end|>"], decode_special_tokens = True)
    events = _feed(gen, job, tok["eos"])
    _check_end(gen, job, events, "stop_string", "", [tok["eos"]], held = "<|im_end|>")


# ---------------------------------------------------------------------------
# Banned strings on the terminal token, checkpoint reentrancy and requeue
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("end", END)
@pytest.mark.parametrize("pieces", [[b"Secret"], [b"sec", b"ret"]])
def test_complete_banned_string_on_terminal_token_is_suppressed(end, pieces):
    gen, tok, bad = _gen_pieces(pieces, ok = b"ok ")
    job, flt = _start(
        gen, end, 1 + len(bad),
        banned_strings = ["secret"],
        return_probs = True,
        return_top_tokens = 2,
        return_logits = True,
    )
    events = _feed(gen, job, (tok["ok"], 0.9), *bad)
    suppressed = (b"".join(pieces).decode(), bad)
    _check_end(gen, job, events, end, "ok ", [tok["ok"]], probs = [0.9], suppressed = suppressed)
    for k in ("text", "token_ids", "token_probs", "top_k_tokens", "top_k_probs", "logits"):
        assert k not in events[-1]
    if flt is not None:
        # Rolled back over the suppressed tokens, and no resampling loop: the job ended
        assert flt.count == 1 and flt.is_active is True


@pytest.mark.parametrize("end", END)
def test_partial_banned_prefix_on_terminal_token_is_released(end):
    gen, tok = _make_vocab_and_gen({"ok": b"ok ", "sec": b"sec"})
    job, _ = _start(gen, end, 2, banned_strings = ["secret"], return_probs = True)
    events = _feed(gen, job, (tok["ok"], 0.9), (tok["sec"], 0.6))
    _check_end(gen, job, events, end, "ok sec", [tok["ok"], tok["sec"]], probs = [0.9, 0.6])


def test_partial_banned_prefix_masking_shorter_full_banned_on_terminal_token():
    gen, tok = _make_vocab_and_gen({"ab": b"ab"})
    job = gen.start_job(max_new_tokens = 1, banned_strings = ["abc", "b"])
    events = _feed(gen, job, tok["ab"])
    _check_end(gen, job, events, "max_new_tokens", "", [], suppressed = ("ab", [tok["ab"]]))


def test_terminal_banned_suppress_checks_stop_strings_on_restored_prefix():
    gen, tok = _make_vocab_and_gen({"xy": b"XY", "bad": b"bad"})
    job = gen.start_job(
        max_new_tokens = 2,
        stop_conditions = ["XYZ", "Y"],
        banned_strings = ["bad"],
        return_probs = True,
    )
    # "XY" is held because partial "XYZ" at 0 masks full "Y" at 1; "bad" then hits max_new_tokens and is
    # suppressed, and the restored "XY" must still stop on "Y"
    events = _feed(gen, job, (tok["xy"], 0.8), (tok["bad"], 0.7))
    assert "text" not in events[0]
    _check_end(
        gen, job, events, "stop_string", "X", [tok["xy"]],
        probs = [0.8], held = "Y", suppressed = ("bad", [tok["bad"]])
    )
    assert events[-1]["eos_triggering_string"] == "Y"


def test_reentrancy_non_terminal_rewind_then_terminal_banned_suppress():
    gen, tok = _make_vocab_and_gen({"bad": b"bad", "ok": b"ok ", "evil": b"evil"})
    job = gen.start_job(max_new_tokens = 2, banned_strings = ["bad", "evil"], return_probs = True)
    (r1,) = _feed(gen, job, tok["bad"])
    _check_rewound(job, r1, "bad", [tok["bad"]], explored = [tok["bad"]])

    events = _feed(gen, job, (tok["ok"], 0.8), (tok["evil"], 0.5))
    assert job.checkpoint is None
    _check_end(
        gen, job, events, "max_new_tokens", "ok ", [tok["ok"]],
        probs = [0.8], suppressed = ("evil", [tok["evil"]])
    )


def test_terminal_banned_page_boundary_and_recurrent_state_safe():
    gen, tok = _make_vocab_and_gen({"ab": b"ab", "cd": b"cd", "ef": b"ef"}, max_pages = 8)
    job = gen.start_job(prompt_len = PAGE_SIZE - 2, max_new_tokens = 3, banned_strings = ["abcdef"])
    fake_rc = _FakeRecurrentCache()
    fake_state = _FakeRecurrentState()
    gen.recurrent_cache = fake_rc
    job.recurrent_state = fake_state
    _feed(gen, job, tok["ab"], tok["cd"])

    # Simulate a rolling/last checkpoint sitting at the page boundary completed during the hold
    job.rolling_stash = {"position": PAGE_SIZE}
    job.last_recurrent_checkpoint_pos = PAGE_SIZE

    events = _feed(gen, job, tok["ef"])
    suppressed = ("abcdef", [tok["ab"], tok["cd"], tok["ef"]])
    _check_end(gen, job, events, "max_new_tokens", "", [], suppressed = suppressed)

    # Page 0 was truncated back below PAGE_SIZE and must not carry a content hash
    page0 = job.sequences[0].allocated_pages[0]
    assert page0.kv_position == PAGE_SIZE - 3
    assert not is_content_hash(page0.phash)
    # Rolling checkpoint past target was recycled, and recurrent_state was not freed mid-EOS
    assert job.rolling_stash is None
    assert len(fake_rc.recycled) == 1
    assert job.last_recurrent_checkpoint_pos is None
    assert fake_state.freed is False


def test_requeue_coinciding_with_max_new_tokens_still_enforces_strings():
    gen, tok = _make_vocab_and_gen({"bad": b"bad", "stop": b"STOPtail"})

    # requeue_due() is True on the same token as max_new_tokens
    job1 = gen.start_job(max_new_tokens = 1, banned_strings = ["bad"])
    job1.max_rq_tokens = job1.rq_margin = 1
    events = _feed(gen, job1, tok["bad"])
    _check_end(gen, job1, events, "max_new_tokens", "", [], suppressed = ("bad", [tok["bad"]]))

    job2 = gen.start_job(max_new_tokens = 1, stop_conditions = ["STOP"])
    job2.max_rq_tokens = job2.rq_margin = 1
    events = _feed(gen, job2, tok["stop"])
    _check_end(gen, job2, events, "stop_string", "", [tok["stop"]], held = "STOPtail")


# ---------------------------------------------------------------------------
# Unicode: split characters, stop strings and invalid bytes on the terminal token
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("end", END)
def test_unicode_split_char_completes_stop_string_on_terminal_token(end):
    gen, tok = _make_vocab_and_gen({"c1": b"caf\xc3", "c2": b"\xa9!"})
    job, _ = _start(gen, end, 2, stop_conditions = ["café"], return_probs = True)
    events = _feed(gen, job, (tok["c1"], 0.8), (tok["c2"], 0.7))
    assert "text" not in events[0]
    ids = [tok["c1"], tok["c2"]]
    _check_end(gen, job, events, "stop_string", "", ids, probs = [0.8, 0.7], held = "café!")


def test_unicode_interior_invalid_byte_before_stop_string_never_reinjects_stop():
    gen, tok = _make_vocab_and_gen({"bad_byte": b"\xc3", "stop": b"STOPtail"})
    job = gen.start_job(max_new_tokens = 2, stop_conditions = ["STOP"])
    events = _feed(gen, job, tok["bad_byte"], tok["stop"])
    assert "text" not in events[0]
    _check_end(gen, job, events, "stop_string", "�", [tok["bad_byte"], tok["stop"]], held = "STOPtail")


@pytest.mark.parametrize("piece, stop, text, held", [
    (b"okSTOP\xc3", ["STOP"], "ok", "STOP�"),
    (b"ok\xc3", ["STOP"], "ok�", None),
])
def test_unicode_trailing_incomplete_byte_on_terminal_token(piece, stop, text, held):
    gen, _, ids = _gen_pieces([piece])
    job = gen.start_job(max_new_tokens = 1, stop_conditions = stop)
    events = _feed(gen, job, *ids)
    _check_end(gen, job, events, "stop_string" if held else "max_new_tokens", text, ids, held = held)


# ---------------------------------------------------------------------------
# AUD-24: banned strings over characters split across tokens
# ---------------------------------------------------------------------------


SPLITS = [
    ("é", [1]),               # 2 bytes
    ("€", [1]),               # 3 bytes, 1 + 2
    ("€", [1, 2]),            # 3 bytes, one per token
    ("\U0001f600", [3]),           # 4 bytes, 3 + 1
    ("\U0001f600", [1, 2, 3]),     # 4 bytes, one per token
]
MODES = END + ["slack"]


def _ban_held(gen, job, ids, explored):
    """Feed held pieces, then the last one completing a banned match; checks the checkpoint counts each piece"""
    offset0 = job.checkpoint["offset"] if job.checkpoint else 0
    events = _feed(gen, job, *ids[:-1])
    for r in events:
        assert "text" not in r and "token_ids" not in r
    assert job.checkpoint["offset"] == offset0 + len(ids) - 1
    assert job.checkpoint["explored_tokens"] == explored
    events += _feed(gen, job, ids[-1])
    return events


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("char, cuts", SPLITS)
def test_banned_split_char_rewinds_the_whole_character(char, cuts, mode):
    pieces = _split(char, cuts)
    gen, tok, ids = _gen_pieces(pieces, u1 = b"\xc3", u2 = b"\xbc")
    n = len(ids)
    job, flt = _start(gen, "max_new_tokens" if mode == "slack" else mode, n + (2 if mode == "slack" else 0),
                      banned_strings = [char], return_probs = True)
    events = _ban_held(gen, job, ids, explored = [ids[0]])
    r = events[-1]
    if mode != "slack":
        _check_end(gen, job, events, mode, "", [], suppressed = (char, ids))
        if flt is not None:
            assert flt.count == 0
        return

    # With room left: rewound from the character's first piece, which the resample may not pick again
    _check_rewound(job, r, char, ids, explored = [ids[0]])
    assert job.new_tokens == 0 and len(job.sequences[0].sequence_ids) == len(job.sequences[0].input_ids)
    # A held character at the resampled position reopens the checkpoint there, and is not banned
    events = _feed(gen, job, (tok["u1"], 0.6))
    assert job.checkpoint["offset"] == 1 and job.checkpoint["explored_tokens"] == [ids[0], tok["u1"]]
    events += _feed(gen, job, (tok["u2"], 0.5))
    assert job.checkpoint is None and not events[-1]["eos"]
    _check_kept(gen, job, events, "ü", [tok["u1"], tok["u2"]], probs = [0.6, 0.5])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pieces, banned", [
    ([b"ca", b"f\xc3", b"\xa9"], "café"),                 # ASCII prefix, then a split character
    ([b"\xe6\x97", b"\xa5\xe6", b"\x9c\xac"], "日本"),  # one piece ends a character and starts the next
])
def test_banned_prefix_over_split_chars_counts_every_held_token(pieces, banned, mode):
    gen, tok, ids = _gen_pieces(pieces, ok = b"ok ", x = b"x")
    n = 1 + len(ids)
    job, flt = _start(gen, "max_new_tokens" if mode == "slack" else mode, n + (1 if mode == "slack" else 0),
                      banned_strings = [banned], return_probs = True)
    first = _feed(gen, job, (tok["ok"], 0.9))
    events = first + _ban_held(gen, job, ids, explored = [ids[0]])
    if mode != "slack":
        _check_end(gen, job, events, mode, "ok ", [tok["ok"]], probs = [0.9], suppressed = (banned, ids))
        if flt is not None:
            assert flt.count == 1
        return
    _check_rewound(job, events[-1], banned, ids, explored = [ids[0]])
    events += _feed(gen, job, (tok["x"], 0.4))
    assert not events[-1]["eos"] and job.checkpoint is None
    _check_kept(gen, job, events, "ok x", [tok["ok"], tok["x"]], probs = [0.9, 0.4])


LONE_FFFD = [b"\xef\xbf\xbd", b"\xff"]   # a literal U+FFFD, and an invalid byte that decodes to one for good


@pytest.mark.parametrize("lone", LONE_FFFD)
def test_legit_replacement_char_is_kept_under_banned_strings(lone):
    gen, tok, (lone_id,) = _gen_pieces([lone], ok = b"ok")
    job = gen.start_job(max_new_tokens = 2, banned_strings = ["bad"], return_probs = True)
    events = _feed(gen, job, (lone_id, 0.8))
    assert "text" not in events[0] and job.checkpoint["offset"] == 1
    events += _feed(gen, job, (tok["ok"], 0.7))
    _check_end(gen, job, events, "max_new_tokens", "�ok", [lone_id, tok["ok"]], probs = [0.8, 0.7])


@pytest.mark.parametrize("lone", LONE_FFFD)
@pytest.mark.parametrize("after", [[b"bad"], [b"\xc3", b"\xa9"], [b"b", b"\xc3", b"\xa9"]])
def test_banned_match_after_legit_replacement_char_keeps_it(lone, after):
    # The hold opened by the U+FFFD moves past it once the decode is final: only the banned match is rewound
    gen, tok, ids = _gen_pieces([lone] + after)
    lone_id, bad = ids[0], ids[1:]
    job = gen.start_job(max_new_tokens = 8, banned_strings = ["bad", "é", "bé"], return_probs = True)
    events = _feed(gen, job, (lone_id, 0.8), *bad)
    _check_rewound(job, events[-1], b"".join(after).decode(), bad, explored = [bad[0]], emitted = "�")
    _check_kept(gen, job, events, "�", [lone_id], probs = [0.8])


@pytest.mark.parametrize("hit", [True, False])
def test_split_char_hold_defers_the_page_it_completes(hit):
    # The page completes on the second piece, with the first piece in it: published only if nothing is rewound
    gen, _, ids = _gen_pieces([b"\xc3", b"\xa9"])
    job = gen.start_job(prompt_len = PAGE_SIZE - 1, max_new_tokens = 4, banned_strings = ["é" if hit else "x"])
    events = _feed(gen, job, *ids)
    page0 = job.sequences[0].allocated_pages[0]
    if hit:
        _check_rewound(job, events[-1], "é", ids, explored = [ids[0]])
        assert page0.kv_position == PAGE_SIZE - 2
        assert not is_content_hash(page0.phash)
    else:
        assert events[-1]["text"] == "é" and job.checkpoint is None
        assert page0.kv_position == PAGE_SIZE and is_content_hash(page0.phash)


def test_split_char_hold_carries_over_a_requeue_without_banned_strings():
    # Nothing rewinds past a requeue: the pieces are kept held for the next segment instead of emitted broken
    gen, _, ids = _gen_pieces([b"\xc3", b"\xa9"])
    job = gen.start_job(max_new_tokens = 4, stop_conditions = ["STOP"])
    job.max_rq_tokens = job.rq_margin = 1
    (r,) = _feed(gen, job, ids[0])
    assert r["requeue"] and "text" not in r and "token_ids" not in r
    assert job.checkpoint is None
    assert job.held_tokens.torch().tolist() == [[ids[0]]]


@pytest.mark.parametrize("hit", [True, False])
def test_split_char_hold_defers_a_requeue_under_banned_strings(hit):
    # Under banned strings the pieces can't go into the next segment's prompt, where nothing could rewind them
    # (AUD-23): the requeue waits until the character is resolved. tests/test_requeue_strings.py drives real requeues
    gen, tok, ids = _gen_pieces([b"\xc3", b"\xa9"], ok = b"ok")
    job = gen.start_job(max_new_tokens = 4, banned_strings = ["é" if hit else "x"])
    job.max_rq_tokens = job.rq_margin = 1
    (r,) = _feed(gen, job, ids[0])
    assert "requeue" not in r and "text" not in r and job.checkpoint["offset"] == 1
    (r,) = _feed(gen, job, ids[1])
    if hit:
        _check_rewound(job, r, "é", ids, explored = [ids[0]])
        assert "requeue" not in r
        (r,) = _feed(gen, job, tok["ok"])
        assert r["requeue"] and r["text"] == "ok"
    else:
        assert r["requeue"] and r["text"] == "é"
    assert job.checkpoint is None


# Banned strings are not checked while a character is held, so the checkpoint the hold opened never moves past
# held text with a complete or partial banned string in it: the whole hold is rewound
BANNED_IN_HOLD = [
    ([b"\xc3", b"\xa9\xc3", b"x"], "é"),          # a piece completes the banned character and opens another
    ([b"bad\xc3", b"x"], "bad"),                    # banned text and an incomplete character in one piece
    ([b"bad\x80", b"\xc3", b"\xa9"], "bad"),       # banned text and an invalid byte, then a split character
    ([b"\x80", b"x"], "�"),                    # a banned U+FFFD from an invalid byte
    ([b"\xff", b"\xc3", b"\xa9"], "�é"),       # a banned string whose first part is the U+FFFD
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("pieces, banned", BANNED_IN_HOLD)
def test_banned_string_inside_a_hold_rewinds_the_whole_hold(pieces, banned, mode):
    gen, tok, ids = _gen_pieces(pieces, ok = b"ok ", x = b"y")
    text = b"".join(pieces).decode("utf-8", errors = "replace")
    n = 1 + len(ids)
    job, flt = _start(gen, "max_new_tokens" if mode == "slack" else mode, n + (1 if mode == "slack" else 0),
                      banned_strings = [banned], return_probs = True)
    events = _feed(gen, job, (tok["ok"], 0.9), *ids)
    if mode != "slack":
        _check_end(gen, job, events, mode, "ok ", [tok["ok"]], probs = [0.9], suppressed = (text, ids))
        if flt is not None:
            assert flt.count == 1
        return
    _check_rewound(job, events[-1], text, ids, explored = [ids[0]])
    events += _feed(gen, job, (tok["x"], 0.4))
    assert not events[-1]["eos"] and job.checkpoint is None
    _check_kept(gen, job, events, "ok y", [tok["ok"], tok["x"]], probs = [0.9, 0.4])


@pytest.mark.parametrize("end", END)
def test_banned_char_completed_inside_a_hold_on_the_terminal_token(end):
    # The last token leaves a new character truncated: the decode is final, and the banned one in it is rewound
    gen, tok, ids = _gen_pieces([b"\xc3", b"\xa9\xc3", b"\xe2"])
    job, _ = _start(gen, end, len(ids), banned_strings = ["é"])
    events = _feed(gen, job, *ids)
    _check_end(gen, job, events, end, "", [], suppressed = ("é��", ids))


# The held text a checkpoint snapshots is what the tokens before it decode to: a subpart truncated before ASCII
# is one U+FFFD however many pieces it was split over, and a character a piece completes is repaired
REPAIRED_BEFORE = [
    ([b"\xe2", b"\x80"], "�"),
    ([b"\xf0", b"\x9f", b"\x98"], "�"),
    ([b"\xc3", b"\xa9\xc3"], "é�"),
]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("split_bad", [False, True])
@pytest.mark.parametrize("banned", ["bad", "b"])
@pytest.mark.parametrize("before, kept", REPAIRED_BEFORE)
def test_banned_match_after_a_repaired_hold_keeps_the_repaired_text(before, kept, banned, split_bad, mode):
    bad = [b"ba", b"d"] if split_bad and banned == "bad" else [b"bad"]
    gen, tok, ids = _gen_pieces(before + bad, x = b"x")
    before_ids, bad_ids = ids[:len(before)], ids[len(before):]
    n = len(ids)
    job, flt = _start(gen, "max_new_tokens" if mode == "slack" else mode, n + (1 if mode == "slack" else 0),
                      banned_strings = [banned], return_probs = True)
    events = _feed(gen, job, *[(t, 0.5) for t in ids])
    probs = [0.5] * len(before_ids)
    suppressed = b"".join(bad).decode()
    if mode != "slack":
        _check_end(gen, job, events, mode, kept, before_ids, probs = probs, suppressed = (suppressed, bad_ids))
        if flt is not None:
            assert flt.count == len(before_ids)
        return
    _check_rewound(job, events[-1], suppressed, bad_ids, explored = [bad_ids[0]], emitted = kept)
    _check_kept(gen, job, events, kept, before_ids, probs = probs)
    events += _feed(gen, job, (tok["x"], 0.4))
    assert not events[-1]["eos"] and job.checkpoint is None
    _check_kept(gen, job, events, kept + "x", before_ids + [tok["x"]], probs = probs + [0.4])


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("before, kept", REPAIRED_BEFORE)
def test_banned_match_after_a_forced_hold_keeps_the_decoded_text(before, kept, mode):
    # Forced pieces are held without banned-string checks, so no checkpoint covers them: the one the match opens
    # snapshots their decode, not their concatenated pieces
    gen, tok, ids = _gen_pieces(before + [b"bad"], x = b"x")
    before_ids, bad_id = ids[:-1], ids[-1]
    n = len(ids)
    job, flt = _start(gen, "max_new_tokens" if mode == "slack" else mode, n + (1 if mode == "slack" else 0),
                      banned_strings = ["bad"])
    events = []
    for t in before_ids:
        job.forced_sample = True   # what Job.get_forced_token() marks for the token in flight
        events += _feed(gen, job, t)
        assert job.checkpoint is None and "text" not in events[-1]
    events += _feed(gen, job, bad_id)
    if mode != "slack":
        _check_end(gen, job, events, mode, kept, before_ids, suppressed = ("bad", [bad_id]))
        return
    _check_rewound(job, events[-1], "bad", [bad_id], explored = [bad_id], emitted = kept)
    _check_kept(gen, job, events, kept, before_ids)
