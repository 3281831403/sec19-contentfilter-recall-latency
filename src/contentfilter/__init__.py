"""Content filter over words and adjacent word pairs (initial build).

The filter scores a document by summing a signed byte weight for the terms it
contains and flags it when the score passes a learned line.  Weights live in a
shared table of sixty four slots keyed by a short fingerprint, so a compact
vocabulary fills distinct slots.
"""

import hashlib
import math
import struct

_MAGIC = b"CF1"
_ALPHA = 0.5
_SLOTS = 128


def _terms(tokens):
    terms = []
    for index, token in enumerate(tokens):
        terms.append(("w", int(token)))
        if index + 1 < len(tokens):
            terms.append(("b", int(token), int(tokens[index + 1])))
    return terms


def _counts(samples):
    positive = {}
    negative = {}
    total_positive = 0
    total_negative = 0
    for item in samples:
        if item["label"]:
            total_positive += 1
            bucket = positive
        else:
            total_negative += 1
            bucket = negative
        for term in set(_terms(item["tokens"])):
            bucket[term] = bucket.get(term, 0) + 1
    return positive, negative, total_positive, total_negative


def _slot(term):
    text = "|".join(str(part) for part in term).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(text, digest_size=4).digest(), "big") % _SLOTS


def _best_line(scored):
    candidates = sorted({total for total, _ in scored})
    if not candidates:
        return 0
    best = candidates[0]
    best_f1 = -1.0
    for cut in candidates:
        tp = fp = fn = 0
        for total, label in scored:
            guess = total >= cut
            if label and guess:
                tp += 1
            elif label:
                fn += 1
            elif guess:
                fp += 1
        denominator = 2 * tp + fp + fn
        f1 = (2 * tp / denominator) if denominator else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best = cut
    return best


def fit(samples):
    positive, negative, total_positive, total_negative = _counts(samples)
    weights = [0.0] * _SLOTS
    for term in set(positive) | set(negative):
        hit = positive.get(term, 0)
        miss = negative.get(term, 0)
        p_pos = (hit + _ALPHA) / (total_positive + 2 * _ALPHA) if total_positive else _ALPHA
        p_neg = (miss + _ALPHA) / (total_negative + 2 * _ALPHA) if total_negative else _ALPHA
        weights[_slot(term)] += math.log(p_pos / p_neg)
    max_abs = max((abs(value) for value in weights), default=0.0) or 1.0
    scale = 127.0 / max_abs
    codes = [max(-127, min(127, int(round(value * scale)))) for value in weights]
    scored = []
    for item in samples:
        total = 0
        for term in set(_terms(item["tokens"])):
            total += codes[_slot(term)]
        scored.append((total, item["label"]))
    line = _best_line(scored)
    return {"scale": scale, "line": line, "codes": codes}


def score(model, queries):
    codes = model["codes"]
    line = model["line"]
    out = []
    for query in queries:
        total = 0
        for term in set(_terms(query)):
            total += codes[_slot(term)]
        out.append(1 if total >= line else 0)
    return out


def serialize(model):
    codes = model["codes"]
    body = struct.pack(">" + "b" * len(codes), *codes)
    return _MAGIC + struct.pack(">dh", model["scale"], model["line"]) + body


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported content filter artifact")
    scale, line = struct.unpack(">dh", data[len(_MAGIC):len(_MAGIC) + 10])
    start = len(_MAGIC) + 10
    codes = list(struct.unpack(">" + "b" * _SLOTS, data[start:start + _SLOTS]))
    return {"scale": scale, "line": line, "codes": codes}
