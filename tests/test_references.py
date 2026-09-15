"""Cross-reference extraction: the logic that turns prose into REFERENCES edges."""

from src.graph.load_references import extract_refs

ARTICLES = set(range(1, 114))
ANNEXES = {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII"}


def targets(text: str, own_article: int | None = None) -> list[str]:
    return [tid for _, tid, _, _ in extract_refs(text, ARTICLES, ANNEXES, own_article)]


def test_internal_article_and_annex():
    assert targets("high-risk AI systems referred to in Annex III and Article 43") == [
        "art_43", "anx_III",
    ]


def test_paragraph_and_point_suffix_resolve_to_article():
    assert targets("in accordance with Article 6(2), point (a)") == ["art_6"]


def test_external_regulation_reference_is_skipped():
    assert targets("within the meaning of Article 9 of Regulation (EU) 2016/679") == []
    assert targets("as defined in Article 3 of Directive 2014/35/EU") == []
    assert targets("listed in Annex I of Directive 2006/42/EC") == []


def test_article_range_is_expanded():
    assert set(targets("the requirements set out in Articles 8 to 15")) >= {
        f"art_{n}" for n in range(8, 16)
    }


def test_self_reference_is_skipped():
    assert targets("paragraph 1 of Article 6 shall apply", own_article=6) == []


def test_nonexistent_targets_are_skipped():
    assert targets("see Article 999 and Annex XX") == []
