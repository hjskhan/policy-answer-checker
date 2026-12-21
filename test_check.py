"""Fast tests use a fake judge. Tests marked "model" run the tune and dev cases on the real models.

    uv run pytest                  everything
    uv run pytest -m "not model"   only the fast tests

The held-out cases are not in the test suite on purpose. They are scored by `check.py --score`
only, so that fixing a red test never means tuning against them.
"""

import json

import numpy as np
import pytest

import check
import search
from check import (
    CONTRADICTED,
    NO_CLAIMS,
    NOT_SUPPORTED,
    OFF_TOPIC,
    PARTLY_SUPPORTED,
    SUPPORTED,
    Checker,
    Report,
    is_small_talk,
    join_verdicts,
    judge_part,
    numbers_in,
    precision_recall,
    split_answer,
    split_parts,
    unmatched,
)
from search import OnnxModel, Passage, PolicyIndex, read_document, split_passages

POLICY_PDF = check.HERE / "Support-Policy.pdf"
CASES = check.load_cases()


# ---------------------------------------------------------------- splitting the answer

def test_greetings_and_questions_are_skipped_but_reported():
    claims, skipped = split_answer("Hi there! Refunds take 5 days. Can I help with more?")
    assert claims == ["Refunds take 5 days."]
    assert skipped == ["Hi there!", "Can I help with more?"]


@pytest.mark.parametrize("sentence", CASES["small_talk"])
def test_bot_sign_offs_are_skipped(sentence):
    assert is_small_talk(sentence)


@pytest.mark.parametrize("sentence", CASES["not_small_talk"])
def test_a_claim_that_starts_politely_is_not_skipped(sentence):
    assert not is_small_talk(sentence)
    assert split_answer(sentence)[0] == [sentence]


def test_a_two_word_sentence_is_not_mistaken_for_a_name():
    assert split_answer("Certificates expire.")[0] == ["Certificates expire."]
    assert split_answer("Best regards, Sam")[0] == []


def test_numbered_lists_and_markdown_are_stripped():
    text = "## Summary\n1. Refunds take **5** days.\n2) See [our policy](https://x.y) for *details*.\n> Quoted line."
    assert split_answer(text)[0] == [
        "Summary", "Refunds take 5 days.", "See our policy for details.", "Quoted line."
    ]


def test_abbreviations_do_not_end_a_sentence():
    claims, _ = split_answer("Dr. Smith wrote the policy. It applies to Northwind Inc. customers. Ask Mr. Lee.")
    assert claims == ["Dr. Smith wrote the policy.", "It applies to Northwind Inc. customers.", "Ask Mr. Lee."]


@pytest.mark.parametrize("claim, count", [
    ("You can cancel any time, and we refund unused days.", 2),
    ("Refunds go to your card and you also get a voucher.", 2),
    ("We use physical, electronic, and managerial safeguards.", 1),
    ("You must complete every module and score at least 70%.", 1),
    ("If you cancel, and you ask us, we refund you.", 1),
])
def test_split_parts(claim, count):
    assert len(split_parts(claim)) == count


# ---------------------------------------------------------------- the must-match rule

def test_numbers_in():
    assert numbers_in("After three failed payments, 70% by 17:00") == {"3", "70%", "17:00"}
    assert numbers_in("No one under eighteen (18)") == {"18"}
    assert numbers_in("fifteen percent off") == {"15%"}
    assert numbers_in("15 per cent off") == {"15%"}
    assert numbers_in("within a fortnight") == {"14"}
    assert numbers_in("half the course") == {"50%"}


def test_absolutes_must_appear_in_the_passage():
    refund_rule = "You may request a refund within 14 days."
    assert unmatched("You can request a refund at any time.", refund_rule) == {'"any time"'}
    assert unmatched("We guarantee a reply within 2 days.", "We aim to reply within 2 days.") == {'"guarantee"'}
    assert unmatched("You can cancel at any time.", "You can cancel at any time from your account page.") == set()
    assert unmatched("Complete every module.", "Complete all modules.") == set()


# ---------------------------------------------------------------- the rules

def part(text, *rows):
    """rows are (passage text, similarity, conflicts, backs)"""
    found = [(Passage(r[0], "", ""), r[1]) for r in rows]
    return judge_part(text, found, np.array([[r[2], r[3], 1 - r[2] - r[3]] for r in rows]))


def test_wrong_number_is_never_supported_even_if_the_judge_says_so():
    result = part("Deleted in 30 days.", ("Deleted in 45 days.", 0.9, 0.0, 0.99))
    assert result.verdict == NOT_SUPPORTED
    assert "30" in result.reason


def test_an_absolute_is_never_supported_without_the_same_promise():
    result = part("We guarantee a reply in 2 days.", ("We aim to reply in 2 days.", 0.9, 0.0, 0.99))
    assert result.verdict == NOT_SUPPORTED
    assert "guarantee" in result.reason


def test_conflict_only_counts_on_the_same_topic():
    assert part("Bananas are blue.", ("Refunds take days.", 0.1, 0.99, 0.0)).verdict == OFF_TOPIC
    assert part("Cards refund.", ("Cards do not refund.", 0.9, 0.99, 0.0)).verdict == CONTRADICTED


def test_support_from_the_closest_passage_wins_over_a_conflict_further_away():
    rows = [("Same fact.", 0.9, 0.0, 0.95), ("Other rule.", 0.8, 0.95, 0.0)]
    assert part("Same fact.", *rows).verdict == SUPPORTED


def test_a_conflict_in_the_closest_passage_wins_over_support_further_away():
    rows = [
        ("Each account is for one person and may not be shared.", 0.87, 0.99, 0.0),
        ("You may email us to request access to your information.", 0.44, 0.01, 0.84),
    ]
    result = part("Accounts may be shared.", *rows)
    assert result.verdict == CONTRADICTED
    assert result.evidence.startswith("Each account")


@pytest.mark.parametrize("verdicts, expected", [
    ([SUPPORTED, SUPPORTED], SUPPORTED),
    ([SUPPORTED, CONTRADICTED], PARTLY_SUPPORTED),
    ([NOT_SUPPORTED, CONTRADICTED], CONTRADICTED),
    ([OFF_TOPIC, NOT_SUPPORTED], NOT_SUPPORTED),
])
def test_join_verdicts(verdicts, expected):
    assert join_verdicts(verdicts) == expected


def test_an_answer_with_nothing_to_check_fails_closed():
    report = Report([], ["Hi there!"])
    assert report.status == NO_CLAIMS
    assert report.ok is False
    assert NO_CLAIMS in check.format_report(report)


def test_precision_and_recall_per_verdict():
    rows = precision_recall([(SUPPORTED, SUPPORTED), (SUPPORTED, NOT_SUPPORTED), (CONTRADICTED, SUPPORTED)])
    assert (SUPPORTED, "1/2", "1/2", 2) in rows
    assert (CONTRADICTED, "-", "0/1", 1) in rows


# ---------------------------------------------------------------- the policy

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


def test_oversized_pdfs_are_refused(monkeypatch):
    monkeypatch.setattr(search, "MAX_PDF_PAGES", 0)
    with pytest.raises(ValueError, match="pages"):
        read_document(POLICY_PDF)
    monkeypatch.setattr(search, "MAX_PDF_PAGES", 500)
    monkeypatch.setattr(search, "MAX_PDF_BYTES", 10)
    with pytest.raises(ValueError, match="MB"):
        read_document(POLICY_PDF)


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


def test_no_cache_keeps_the_policy_off_the_disk(tmp_path, monkeypatch):
    monkeypatch.setattr("search.INDEX_FOLDER", tmp_path / "index")
    policy = tmp_path / "policy.txt"
    policy.write_text("Refunds take 5 days.", encoding="utf-8")
    PolicyIndex.build([policy], FakeEmbedder(), use_cache=False)
    assert not (tmp_path / "index").exists()


def test_best_match_by_meaning_is_not_outvoted_by_common_words():
    passages = [Passage(f"you with {i}", "", "") for i in range(30)] + [Passage("target", "", "")]
    vectors = np.array([[0.1]] * 30 + [[0.9]], dtype=np.float32)
    found = PolicyIndex(passages, vectors).search("you with nothing", np.array([1.0]))
    assert found[0][0].text == "target"
    assert len(found) == 10


def test_keyword_scores_rank_the_passage_with_the_rare_word_first():
    passages = [Passage("refunds take days", "", ""), Passage("refunds take weeks", "", ""), Passage("hello", "", "")]
    index = PolicyIndex(passages, np.zeros((3, 1), dtype=np.float32))
    scores = index.keyword_scores("how many weeks")
    assert scores.argmax() == 1 and scores[2] == 0


def test_support_from_an_unrelated_passage_does_not_count():
    assert part("Paris is big.", ("Email us.", 0.02, 0.0, 0.9)).verdict == OFF_TOPIC


def test_a_model_file_with_the_wrong_checksum_is_refused(tmp_path, monkeypatch):
    fake = tmp_path / "tokenizer.json"
    fake.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(search, "hf_hub_download", lambda *a, **k: str(fake))
    monkeypatch.setitem(search.CHECKSUMS, ("fake/model", "tokenizer.json"), "0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        OnnxModel("fake/model", "rev")


# ---------------------------------------------------------------- the checker and the command line

class CountingJudge:
    """Backs every pair, and counts how many it was asked about."""

    def __init__(self):
        self.pairs = 0

    def __call__(self, pairs):
        self.pairs += len(pairs)
        return np.tile([0.0, 0.9, 0.1], (len(pairs), 1))


def test_a_repeated_sentence_is_judged_once(tmp_path, monkeypatch):
    monkeypatch.setattr("search.INDEX_FOLDER", tmp_path / "index")
    policy = tmp_path / "policy.txt"
    policy.write_text("Refunds take 5 days.", encoding="utf-8")
    judge = CountingJudge()
    checker = Checker([policy], judge=judge, embedder=FakeEmbedder())
    report = checker.check("Refunds take 5 days. " * 20)
    assert len(report.claims) == 20
    assert judge.pairs == 1
    assert report.ok


class FakeChecker:
    """Stands in for Checker in command line tests: supports one sentence, nothing else."""

    def __init__(self, references, limit=10, use_cache=True):
        for path in references:
            read_document(path)

    def check(self, answer, facts=()):
        claims, skipped = split_answer(answer)
        results = []
        for claim in claims:
            verdict = SUPPORTED if claim == "Certificates do not expire." else NOT_SUPPORTED
            results.append(check.ClaimResult(claim, verdict, [
                check.PartResult(claim, verdict, "fake", "Certificates do not expire.", "Certificates", "x", {})
            ]))
        return Report(results, skipped, {f: False for f in facts})


@pytest.fixture
def cli(monkeypatch):
    monkeypatch.setattr(check, "Checker", FakeChecker)
    return check.main


def test_cli_exit_codes(cli, capsys):
    assert cli(["--text", "Certificates do not expire."]) == 0
    assert cli(["--text", "Students get a discount."]) == 1
    assert cli(["--text", ""]) == 1
    assert NO_CLAIMS in capsys.readouterr().out
    assert cli(["--text", "Hi there! Hope this helps."]) == 1
    assert cli(["--text", "Certificates do not expire.", "--fact", "Invoices are kept for 10 years."]) == 1


def test_cli_json_has_a_status_and_ok_flag(cli, capsys):
    assert cli(["--json", "--text", "Certificates do not expire."]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["status"] == SUPPORTED and data["ok"] is True
    assert data["claims"][0]["parts"][0]["evidence"] == "Certificates do not expire."
    assert set(data) == {"claims", "skipped", "facts", "status", "ok"}


@pytest.mark.parametrize("argv", [
    ["--text", "x", "--answer", "x.txt"],
    ["--reference", "missing.pdf", "--text", "x"],
    ["--json"],
])
def test_cli_rejects_bad_arguments(cli, argv):
    with pytest.raises(SystemExit) as error:
        cli(argv)
    assert error.value.code == 2


# ---------------------------------------------------------------- the labelled tune and dev cases

@pytest.fixture(scope="session")
def checker():
    return Checker([POLICY_PDF])


def params(cases):
    """Tune and dev cases only. A known failure must keep failing; if it starts to pass, the test says so."""
    result = []
    for case in cases:
        if case["split"] == "held-out":
            continue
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
