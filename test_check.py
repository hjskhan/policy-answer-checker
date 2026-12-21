"""Fast tests use a fake judge. Tests marked "model" run every labelled case on the real models.

    uv run pytest                  everything
    uv run pytest -m "not model"   only the fast tests
"""

import numpy as np
import pytest

import check
from check import (
    CONTRADICTED, NOT_SUPPORTED, OFF_TOPIC, PARTLY_SUPPORTED, SUPPORTED,
    Checker, join_verdicts, judge_part, numbers_in, split_answer, split_parts,
)
from search import Passage, PolicyIndex, read_document, split_passages

POLICY_PDF = check.HERE / "Support-Policy.pdf"
CASES = check.load_cases()


# ---------------------------------------------------------------- fast tests

def test_greetings_and_questions_are_skipped_but_reported():
    claims, skipped = split_answer("Hi there! Refunds take 5 days. Can I help with more?")
    assert claims == ["Refunds take 5 days."]
    assert skipped == ["Hi there!", "Can I help with more?"]


def test_a_claim_that_starts_politely_is_not_skipped():
    assert split_answer("Sure, you can get a refund after a year.")[0]


@pytest.mark.parametrize("claim, count", [
    ("You can cancel any time, and we refund unused days.", 2),
    ("Refunds go to your card and you also get a voucher.", 2),
    ("We use physical, electronic, and managerial safeguards.", 1),
    ("You must complete every module and score at least 70%.", 1),
    ("If you cancel, and you ask us, we refund you.", 1),
])
def test_split_parts(claim, count):
    assert len(split_parts(claim)) == count


def test_numbers_in():
    assert numbers_in("After three failed payments, 70% by 17:00") == {"3", "70%", "17:00"}
    assert numbers_in("No one under eighteen (18)") == {"18"}


def part(text, *rows):
    """rows are (passage text, similarity, conflicts, backs)"""
    found = [(Passage(r[0], "", ""), r[1]) for r in rows]
    return judge_part(text, found, np.array([[r[2], r[3], 1 - r[2] - r[3]] for r in rows]))


def test_wrong_number_is_never_supported_even_if_the_judge_says_so():
    result = part("Deleted in 30 days.", ("Deleted in 45 days.", 0.9, 0.0, 0.99))
    assert result.verdict == NOT_SUPPORTED
    assert "30" in result.reason


def test_conflict_only_counts_on_the_same_topic():
    assert part("Bananas are blue.", ("Refunds take days.", 0.1, 0.99, 0.0)).verdict == OFF_TOPIC
    assert part("Cards refund.", ("Cards do not refund.", 0.9, 0.99, 0.0)).verdict == CONTRADICTED


def test_support_wins_over_a_conflict_with_another_passage():
    rows = [("Same fact.", 0.9, 0.0, 0.95), ("Other rule.", 0.8, 0.95, 0.0)]
    assert part("Same fact.", *rows).verdict == SUPPORTED


@pytest.mark.parametrize("verdicts, expected", [
    ([SUPPORTED, SUPPORTED], SUPPORTED),
    ([SUPPORTED, CONTRADICTED], PARTLY_SUPPORTED),
    ([NOT_SUPPORTED, CONTRADICTED], CONTRADICTED),
    ([OFF_TOPIC, NOT_SUPPORTED], NOT_SUPPORTED),
])
def test_join_verdicts(verdicts, expected):
    assert join_verdicts(verdicts) == expected


def test_bullets_keep_their_lead_in():
    text = "Sharing\nWe do not share data, except:\n- with a buyer;\n- where the law\n  requires it."
    assert [p.text for p in split_passages(text, "x")] == [
        "We do not share data, except: with a buyer.",
        "We do not share data, except: where the law requires it.",
    ]


def test_pdf_and_markdown_give_the_same_passages():
    pdf, markdown = (
        [(p.section, p.text) for p in split_passages(read_document(path), "x")]
        for path in (POLICY_PDF, check.HERE / "policy.md")
    )
    assert pdf == markdown


class FakeEmbedder:
    def embed(self, texts):
        return np.ones((len(texts), 1), dtype=np.float32)


def test_index_is_saved_and_reused_until_the_document_changes(tmp_path, monkeypatch):
    monkeypatch.setattr("search.INDEX_FOLDER", tmp_path / "index")
    policy = tmp_path / "policy.txt"
    policy.write_text("Refunds take 5 days.", encoding="utf-8")
    PolicyIndex.build([policy], FakeEmbedder())
    assert PolicyIndex.build([policy], None).passages[0].text == "Refunds take 5 days."
    policy.write_text("Refunds take 9 days.", encoding="utf-8")
    assert PolicyIndex.build([policy], FakeEmbedder()).passages[0].text == "Refunds take 9 days."


def test_best_match_by_meaning_is_not_outvoted_by_common_words():
    passages = [Passage(f"you with {i}", "", "") for i in range(30)] + [Passage("target", "", "")]
    vectors = np.array([[0.1]] * 30 + [[0.9]], dtype=np.float32)
    found = PolicyIndex(passages, vectors).search("you with nothing", np.array([1.0]))
    assert found[0][0].text == "target"
    assert len(found) == 10


def test_support_from_an_unrelated_passage_does_not_count():
    assert part("Paris is big.", ("Email us.", 0.02, 0.0, 0.9)).verdict == OFF_TOPIC


# ---------------------------------------------------------------- every labelled case

@pytest.fixture(scope="session")
def checker():
    return Checker([POLICY_PDF])


def params(cases):
    """A known failure must keep failing. If it starts to pass, the test says so."""
    result = []
    for case in cases:
        reason = case.get("known_failure")
        marks = [pytest.mark.xfail(reason=reason, strict=True)] if reason else []
        result.append(pytest.param(case, id=case["id"], marks=marks))
    return result


@pytest.mark.model
@pytest.mark.parametrize("case", params(CASES["claims"]))
def test_claim(checker, case):
    claims = checker.check(case["answer"]).claims
    assert [c.verdict for c in claims] == [case["expect"]]


@pytest.mark.model
@pytest.mark.parametrize("case", params(CASES["missing_facts"]))
def test_missing_facts(checker, case):
    assert checker.check(case["answer"], list(case["facts"])).facts == case["facts"]


@pytest.mark.model
@pytest.mark.parametrize("case", params(CASES["long_answers"]))
def test_long_answer(checker, case):
    assert [c.verdict for c in checker.check(case["answer"]).claims] == case["expect"]
