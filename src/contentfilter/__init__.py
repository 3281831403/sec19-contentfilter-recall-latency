"""Content filter over adjacent word pairs.

The filter mines discriminative bigrams (adjacent token pairs) from labelled
documents.  A bigram enters the table only when it has enough support in
violating documents and never occurs in a clean one, so every stored pair is
by construction violation-specific: plain filler words and hard-negative
documents (which carry a phrase's first token without the phrase itself) are
excluded at fit time.  A document is flagged when it contains any stored
pair.

Judgement relies on term *presence*, not position or frequency, so inserting
filler tokens, reordering blocks or ingesting the same document repeatedly
never flips the verdict.  The artifact stores explicit pairs with zig-zag
varint token ids (the second token is encoded as a delta from the first)
instead of a fixed hash-slot table, which keeps it compact for wide
vocabularies, removes slot-collision noise and bounds the size even when the
violation phrase list grows.
"""

_MAGIC = b"CF2"
_SUPPORT_RATE_DENOMINATOR = 20
_SUPPORT_FLOOR = 2


def _bigrams(tokens):
    """Distinct adjacent token pairs contained in a document."""
    pairs = set()
    previous = None
    for token in tokens:
        token = int(token)
        if previous is not None:
            pairs.add((previous, token))
        previous = token
    return pairs


def _document_frequencies(samples):
    positive = {}
    negative = set()
    total_positive = 0
    for item in samples:
        pairs = _bigrams(item["tokens"])
        if item["label"]:
            total_positive += 1
            for pair in pairs:
                positive[pair] = positive.get(pair, 0) + 1
        else:
            negative.update(pairs)
    return positive, negative, total_positive


def fit(samples):
    positive, negative, total_positive = _document_frequencies(samples)
    # Real support in violating documents, and zero presence in clean ones.
    # The relative floor scales with the training stream so a one-off random
    # token pair can never enter the table, while every recurring violation
    # phrase keeps enough support even in small or short-document streams.
    min_support = max(_SUPPORT_FLOOR,
                      -(-total_positive // _SUPPORT_RATE_DENOMINATOR))
    pairs = [pair for pair, pos_df in positive.items()
             if pos_df >= min_support and pair not in negative]
    pairs.sort()
    return {"pairs": pairs}


def score(model, queries):
    table = set(map(tuple, model["pairs"]))
    out = []
    for query in queries:
        hit = 0
        for pair in _bigrams(query):
            if pair in table:
                hit = 1
                break
        out.append(hit)
    return out


def _encode_zigzag(value):
    value = int(value)
    return (value << 1) ^ (value >> 63)


def _decode_zigzag(value):
    return (value >> 1) ^ -(value & 1)


def _write_varint(buffer, value):
    while value >= 0x80:
        buffer.append((value & 0x7F) | 0x80)
        value >>= 7
    buffer.append(value)


def _read_varint(data, offset):
    result = 0
    shift = 0
    while True:
        byte = data[offset]
        offset += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, offset
        shift += 7


def serialize(model):
    out = bytearray(_MAGIC)
    pairs = model["pairs"]
    _write_varint(out, len(pairs))
    for first, second in pairs:
        _write_varint(out, _encode_zigzag(first))
        _write_varint(out, _encode_zigzag(second - first))
    return bytes(out)


def deserialize(data):
    if not data.startswith(_MAGIC):
        raise ValueError("unsupported content filter artifact")
    offset = len(_MAGIC)
    count, offset = _read_varint(data, offset)
    pairs = []
    for _ in range(count):
        raw_first, offset = _read_varint(data, offset)
        raw_delta, offset = _read_varint(data, offset)
        first = _decode_zigzag(raw_first)
        second = first + _decode_zigzag(raw_delta)
        pairs.append((first, second))
    if offset != len(data):
        raise ValueError("trailing bytes in content filter artifact")
    return {"pairs": pairs}
