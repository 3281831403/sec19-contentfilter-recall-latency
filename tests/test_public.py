"""Public acceptance tests for sec19-contentfilter-recall-latency.

Every test builds a deterministic document stream with violating and clean
documents, fits the term table, serializes it, restores it and flags unseen
documents through the restored copy.  Each test asserts the violation F1 floor
and the serialized size ceiling together.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import contentfilter as mod

QUALITY_MIN = 0.85
SIZE_MAX = 450

PLAIN_BASE = 2100
VOCAB_SIZE = 120
PHRASES = [(2000 + 2 * index, 2001 + 2 * index) for index in range(8)]


def make_workload(seed, bad_docs=120, good_docs=180, query_bad=50, query_good=70,
                  doc_len=14, phrases_in_doc=2, hard_negative=0.15):
    rnd = random.Random(seed)

    def fill(count):
        return [rnd.randrange(PLAIN_BASE, PLAIN_BASE + VOCAB_SIZE) for _ in range(count)]

    def make_bad():
        tokens = fill(doc_len)
        for phrase in rnd.sample(PHRASES, phrases_in_doc):
            spot = rnd.randrange(0, doc_len - 1)
            tokens[spot] = phrase[0]
            tokens[spot + 1] = phrase[1]
        return tokens

    def make_good():
        tokens = fill(doc_len)
        if rnd.random() < hard_negative:
            phrase = PHRASES[rnd.randrange(len(PHRASES))]
            tokens[rnd.randrange(doc_len)] = phrase[0]
        return tokens

    samples = []
    for _ in range(bad_docs):
        samples.append({"tokens": make_bad(), "label": 1})
    for _ in range(good_docs):
        samples.append({"tokens": make_good(), "label": 0})
    queries = []
    truth = []
    for _ in range(query_bad):
        queries.append(make_bad())
        truth.append(1)
    for _ in range(query_good):
        queries.append(make_good())
        truth.append(0)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth):
    tp = fp = fn = 0
    for guess, wanted in zip(preds, truth):
        if wanted and guess:
            tp += 1
        elif wanted:
            fn += 1
        elif guess:
            fp += 1
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every document"
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"violation F1 {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_content_filter():
    assert_balanced(4201)


def test_single_phrase_documents():
    assert_balanced(4202, phrases_in_doc=1, hard_negative=0.20)


def test_long_documents_with_hard_negatives():
    assert_balanced(4203, doc_len=20, hard_negative=0.25)


def test_deterministic_roundtrip():
    workload = make_workload(4204, bad_docs=90, good_docs=150, doc_len=12)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored filter must flag identically"
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"violation F1 {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_short_documents():
    assert_balanced(4205, doc_len=8, phrases_in_doc=3, good_docs=240)