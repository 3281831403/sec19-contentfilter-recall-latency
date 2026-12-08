"""Print the violation F1 and the artifact size of the current filter build.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import contentfilter as mod

QUALITY_MIN = 0.85
SIZE_MAX = 450

PHRASE_BASE = 2000
PLAIN_BASE = 2100
PHRASES = [(2000 + 2 * index, 2001 + 2 * index) for index in range(8)]

PROFILES = {
    "small": dict(vocab_size=4, bad_docs=20, good_docs=30, doc_len=3, phrases_in_doc=1, phrase_count=1),
    "large": dict(vocab_size=120, bad_docs=120, good_docs=180, doc_len=14, phrases_in_doc=2, phrase_count=8),
}


def make_workload(seed, vocab_size, bad_docs, good_docs, doc_len, phrases_in_doc,
                  phrase_count, query_bad=50, query_good=70, hard_negative=0.15):
    rnd = random.Random(seed)
    phrases = PHRASES[:phrase_count]

    def fill(count):
        return [rnd.randrange(PLAIN_BASE, PLAIN_BASE + vocab_size) for _ in range(count)]

    def make_bad():
        tokens = fill(doc_len)
        for phrase in rnd.sample(phrases, min(phrases_in_doc, len(phrases))):
            spot = rnd.randrange(0, doc_len - 1)
            tokens[spot] = phrase[0]
            tokens[spot + 1] = phrase[1]
        return tokens

    def make_good():
        tokens = fill(doc_len)
        if rnd.random() < hard_negative:
            phrase = phrases[rnd.randrange(len(phrases))]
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


def run(scale):
    config = PROFILES[scale]
    workload = make_workload(2027, **config)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = mod.score(mod.deserialize(data), workload["queries"])
    tp = fp = fn = 0
    for guess, wanted in zip(preds, workload["truth"]):
        if wanted and guess:
            tp += 1
        elif wanted:
            fn += 1
        elif guess:
            fp += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    quality = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"scale={scale} vocabulary={config['vocab_size']} documents={config['bad_docs'] + config['good_docs']}")
    print(f"quality={quality:.4f} (floor {QUALITY_MIN})")
    print(f"size={len(data)} bytes (ceiling {SIZE_MAX})")
    print("quality_ok=", quality >= QUALITY_MIN)
    print("size_ok=", len(data) <= SIZE_MAX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default="small")
    args = parser.parse_args()
    run(args.scale)


if __name__ == "__main__":
    main()