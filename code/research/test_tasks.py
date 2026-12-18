"""Direct unit tests for research.tasks (stdlib only, no data files)."""
from random import Random

import pytest

from research.tasks import block, digest, generate, pair_scores, pair_stream, partition

PAIR = ((1, 8, 12), (4, 9, 13))
MISSING = 7


def test_digest_is_sha256_hex():
    assert digest(b"") == (
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    assert digest(b"morel") != digest(b"Morel")


def test_partition_sizes_and_disjoint_holdout():
    train, test = partition()
    # C(8,2) key pairs x P(4,2) values x P(4,2) sources = 4032 pairs.
    assert len(test) == 64
    assert len(train) == 4032 - 64
    assert not set(train) & set(test)
    for pair in train + test:
        (a, u, p), (b, v, q) = pair
        assert a < b and u != v and p != q


def test_block_layout_first_two_triples():
    raw = block(PAIR, MISSING)
    assert len(raw) == 24 * 9
    rows = [list(raw[i:i + 9]) for i in range(0, len(raw), 9)]
    context = [1, 8, 12, 4, 9, 13, 16]
    # kind=0 asks for values (8, 9); the missing key answers 33 (none).
    assert rows[:3] == [context + [18, 8], context + [21, 9], context + [24, 33]]
    # kind=1 asks for sources (12, 13) with question codes offset by 8.
    assert rows[3:6] == [context + [26, 12], context + [29, 13], context + [32, 33]]
    # Every triple shares its context and differs only in the last two tokens.
    for i in range(0, 24, 3):
        assert rows[i][:-2] == rows[i + 1][:-2] == rows[i + 2][:-2]


def test_block_rejects_unregistered_layouts():
    with pytest.raises(ValueError, match="unregistered layout"):
        block(PAIR, MISSING, length=7)
    with pytest.raises(ValueError, match="unregistered layout"):
        block(PAIR, MISSING, length=8, gaps=True)
    with pytest.raises(ValueError, match="negative query is present"):
        block(PAIR, PAIR[0][0])


def test_pair_stream_missing_key_is_absent():
    train, _ = partition()
    draws = list(pair_stream(train, Random(0), 20))
    assert len(draws) == 20
    for pair, missing in draws:
        assert missing in range(8)
        assert missing not in (pair[0][0], pair[1][0])


def test_generate_pair_files_are_deterministic_and_sized():
    config = {"tasks": ["pair"], "seeds": [0], "tokens": 192}
    files = generate(config)
    assert files == generate(config)
    assert set(files) == {"pair-0.bin", "t8.bin", "t16.bin", "gap16.bin", "t32.bin", "t64.bin"}
    assert len(files["pair-0.bin"]) == 24 * 9
    # Eval files hold the 64-pair holdout at each registered length.
    assert len(files["t8.bin"]) == 64 * 24 * 9
    assert len(files["t64.bin"]) == 64 * 24 * 65


def test_pair_scores_perfect_predictions():
    raw = block(PAIR, MISSING)
    predictions = [raw[i + 8] for i in range(0, len(raw), 9)]
    scores, errors = pair_scores(raw, 8, predictions)
    assert errors == []
    assert scores["missing_error"] == 0
    for key in ("both", "positive", "fact", "source", "changed",
                "first", "second", "normal", "swapped", "with_none"):
        assert scores[key] == 1, key


def test_pair_scores_rejects_bad_inputs():
    raw = block(PAIR, MISSING)
    with pytest.raises(ValueError, match="invalid evaluation size"):
        pair_scores(raw, 8, [33] * 23)
    with pytest.raises(ValueError, match="bad matched query triple"):
        pair_scores(raw, 8, [34] * 24)
