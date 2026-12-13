"""Variant-preserving product linking (cases from the external review)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from entity_link import Catalogue  # noqa: E402

P = {"a17": {"name": "samsung galaxy a17", "brand": "samsung", "n_reviews": 29},
     "a17_5g": {"name": "samsung galaxy a17 5g", "brand": "samsung", "n_reviews": 33},
     "s25u": {"name": "samsung galaxy s25 ultra", "brand": "samsung", "n_reviews": 20},
     "s25fe": {"name": "samsung galaxy s25 fe", "brand": "samsung", "n_reviews": 30},
     "r15": {"name": "xiaomi redmi 15 5g", "brand": "xiaomi", "n_reviews": 12},
     "ip15": {"name": "iphone 15", "brand": "iphone", "n_reviews": 40},
     "ip15pm": {"name": "iphone 15 pro max", "brand": "iphone", "n_reviews": 5}}
C = Catalogue(P)


def test_variants():
    assert C.link("galaxy a17") == "a17"
    assert C.link("a17 5g") == "a17_5g"
    assert C.link("s25").startswith("ext:")            # base S25 is not in the catalogue: not the Ultra or FE
    assert C.link("s25 ultra") == "s25u"
    assert C.link("redmi 15") == "r15"                 # only a 4G/5G difference, one candidate
    assert C.link("ip 15") == "ip15"
    assert C.link("iphone 15 pro").startswith("ext:")  # Pro is not the Pro Max
    assert C.link("ip15 prm") == "ip15pm"
    assert C.link("ss") == "group:samsung"
