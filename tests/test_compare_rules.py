"""Rule extractor regression tests: the examples of docs/annotation_guidelines.md (cases from the external review)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from compare_rules import extract  # noqa: E402


def lab(text):
    return sorted((t["aspect"], t["label"]) for t in extract(text) if t["object"])


def test_guide_examples():
    assert lab("Pin tụt nhanh hơn iPhone 13") == [("BATTERY", "COM-")]
    assert lab("Pin không trâu bằng A50") == [("BATTERY", "COM-")]
    assert lab("Có hơn A50 không?") == []
    assert lab("Màn hình và pin đều hơn A50") == [("BATTERY", "COM+"), ("SCREEN", "COM+")]
    assert lab("Máy nóng hơn con A50") == [("PERFORMANCE", "COM-")]
    assert lab("Pin trâu hơn con A50") == [("BATTERY", "COM+")]
    assert lab("cấu hình không bằng vsmart") == [("PERFORMANCE", "COM-")]
    assert lab("camera ngang ngửa iphone 13") == [("CAMERA", "EQL")]
