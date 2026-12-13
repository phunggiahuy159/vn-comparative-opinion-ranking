"""Scorer cases from the external review: aspect, winner and model variant must count in the strict metric."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from extractor_agreement import score  # noqa: E402
from extractor_ds import build_units  # noqa: E402

T = lambda s, o, a, l: {"subject": s, "object": o, "aspect": a, "label": l}  # noqa: E731


def test_wrong_aspect_is_not_strict_match():
    r = score({"1": [T("A50", "A51", "CAMERA", "COM+")]}, {"1": [T("A50", "A51", "BATTERY", "COM+")]})
    assert r["pair_F1"] == 1 and r["strict_F1"] == 0


def test_variant_is_not_strict_match():
    r = score({"1": [T("iphone 15 pro", "A51", "BATTERY", "COM+")]}, {"1": [T("iphone 15", "A51", "BATTERY", "COM+")]})
    assert r["pair_F1"] == 1 and r["strict_F1"] == 0


def test_opposite_winners_by_aspect_in_any_order():
    ref = {"1": [T("A", "B", "BATTERY", "COM+"), T("A", "B", "CAMERA", "COM-")]}
    for sys_ in ([T("A", "B", "CAMERA", "COM-"), T("A", "B", "BATTERY", "COM+")],
                 [T("A", "B", "BATTERY", "COM+"), T("A", "B", "CAMERA", "COM-")]):
        r = score({"1": sys_}, ref)
        assert r["epsilon"] == 0 and r["strict_F1"] == 1
    _, units, _ = build_units({"x": {"1": ref["1"]}, "y": {"1": list(reversed(ref["1"]))}})
    assert len(units) == 2


def test_missing_system_sentence_counts_as_miss():
    r = score({}, {"1": [T("A", "B", "BATTERY", "COM+")]})
    assert r["missing_in_system"] == 1 and r["strict_R"] == 0
