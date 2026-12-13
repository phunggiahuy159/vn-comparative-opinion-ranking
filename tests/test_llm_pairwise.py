import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm_pairwise import anonymise, name_variants, one_coin_ds, parse  # noqa: E402


def test_anonymise_masks_names_brands_numbers():
    own = name_variants("samsung galaxy s25 ultra")
    t = anonymise("Galaxy S25 Ultra có pin 5.000 mAh, chip Snapdragon 8 Elite, mạnh hơn iPhone 16 Pro Max.", own,
                  own | name_variants("iphone 16 pro max"))
    low = t.lower()
    for w in ("s25", "samsung", "galaxy", "iphone", "snapdragon", "5.000", "ultra", "pro max"):
        assert w not in low, (w, t)
    assert "máy này" in low and "[số]" in low


def test_parse_verdict():
    assert parse('{"A": "x", "B": "y", "winner": "B"}') == "B"
    assert parse("không có json") is None


def test_one_coin_ds_recovers_good_and_bad_annotators():
    import random
    random.seed(0)
    labels = {}
    for i in range(300):
        truth = random.random() < 0.5
        labels[i] = {"good": int(truth if random.random() < 0.9 else not truth),
                     "ok": int(truth if random.random() < 0.75 else not truth),
                     "bad": int(truth if random.random() < 0.55 else not truth)}
    _, acc = one_coin_ds(labels)
    assert acc["good"] > acc["ok"] > acc["bad"]
    assert abs(acc["good"] - 0.9) < 0.07
