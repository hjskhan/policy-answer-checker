"""Checks each claim in an AI answer against a policy document.

    uv run check.py                                             run the examples
    uv run check.py --reference policy.pdf --answer answer.txt  check your own files
    uv run check.py --score                                     score every labelled case
"""

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from search import BULLET, Embedder, OnnxModel, PolicyIndex, split_sentences

HERE = Path(__file__).parent
JUDGE_MODEL = "cross-encoder/nli-deberta-v3-xsmall"
JUDGE_REVISION = "a150876415327c80daeff35ca6f68f5ed8cf5c24"

SUPPORTED = "SUPPORTED"
PARTLY_SUPPORTED = "PARTLY_SUPPORTED"
CONTRADICTED = "CONTRADICTED"
NOT_SUPPORTED = "NOT_SUPPORTED"
OFF_TOPIC = "OFF_TOPIC"

# Set on the "tune" and "dev" cases, never on the "held-out" ones. See README.md.
BACKS_AT_LEAST = 0.55  # judge score needed to call a claim supported
CONFLICTS_AT_LEAST = 0.9  # judge score needed to call a claim contradicted
SAME_TOPIC_AT_LEAST = 0.54  # similarity a passage needs before its conflict score counts
ON_TOPIC_AT_LEAST = 0.25  # passages below this similarity are ignored; if all are, off topic


# ---------------------------------------------------------------- the answer

SMALL_TALK = re.compile(
    r"(hi|hello|hey|dear)( \w+)?"
    r"|(thanks|thank you)( (so|very) much)?"
    r"( for (your (message|question|email|patience)|reaching out|contacting us|getting in touch))?"
    r"|i hope (this|that) helps|(i am|i'm) happy to help|sure|of course|great question"
    r"|(please )?let me know if you have any (other |more |further )?questions",
    re.IGNORECASE,
)
NEW_CLAUSE = re.compile(
    r"\s*;\s+"
    r"|,\s+(?:and|but|so)\s+(?=(?:you|we|they|it|your|our)\b)"
    r"|\s+(?:and|but)\s+(?=(?:you|we|they|it)\b)",
    re.IGNORECASE,
)
CONDITION = re.compile(r"(if|when|once|unless|after|before|until)\b", re.IGNORECASE)


def split_answer(answer: str) -> tuple[list[str], list[str]]:
    """Returns (claims, skipped). Questions and small talk are not claims."""
    claims, skipped = [], []
    for line in answer.splitlines():
        line = BULLET.sub("", line).replace("**", "").strip()
        for sentence in split_sentences(line):
            is_small_talk = SMALL_TALK.fullmatch(sentence.rstrip("!.,"))
            (skipped if is_small_talk or sentence.endswith("?") else claims).append(sentence)
    return claims, skipped


def split_parts(claim: str) -> list[str]:
    """Splits "A, and we B" into its parts. A conditional sentence stays whole."""
    if CONDITION.match(claim):
        return [claim]
    return [part.strip() for part in NEW_CLAUSE.split(claim) if part.strip()]


# ---------------------------------------------------------------- the number rule

NUMBER_WORDS = "two three four five six seven eight nine ten eleven twelve".split()
NUMBER_WORDS = {word: str(value) for value, word in enumerate(NUMBER_WORDS, start=2)}


def numbers_in(text: str) -> set[str]:
    """Digits, times and percentages, plus the words two to twelve. "One" is too ambiguous."""
    found = set(re.findall(r"\d+(?:[.,:]\d+)*%?", text))
    return found | {NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", text.lower()) if w in NUMBER_WORDS}


# ---------------------------------------------------------------- the judge

class Judge:
    """For (passage, claim) pairs, returns rows of [conflicts, backs, says nothing]."""

    def __init__(self):
        self.model = OnnxModel(JUDGE_MODEL, JUDGE_REVISION)

    def __call__(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        scores = np.zeros((len(pairs), 3))
        by_length = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for start in range(0, len(pairs), 16):
            batch = by_length[start : start + 16]
            logits, _ = self.model.run([pairs[i] for i in batch])
            exp = np.exp(logits - logits.max(axis=1, keepdims=True))
            scores[batch] = exp / exp.sum(axis=1, keepdims=True)
        return scores


# ---------------------------------------------------------------- the verdicts

@dataclass
class PartResult:
    text: str
    verdict: str
    reason: str
    evidence: str
    section: str
    source: str
    scores: dict


@dataclass
class ClaimResult:
    text: str
    verdict: str
    parts: list[PartResult]


@dataclass
class Report:
    claims: list[ClaimResult]
    skipped: list[str]
    facts: dict[str, bool] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return all(c.verdict == SUPPORTED for c in self.claims) and all(self.facts.values())


def judge_part(part: str, found: list, scores: np.ndarray) -> PartResult:
    """Applies the rules to one part. found is [(passage, similarity)], scores has a row for each."""

    def result(verdict: str, i: int, reason: str) -> PartResult:
        passage, similarity = found[i]
        numbers = {
            "backs": round(float(scores[i, 1]), 2),
            "conflicts": round(float(scores[i, 0]), 2),
            "similarity": round(similarity, 2),
        }
        return PartResult(
            part, verdict, reason, passage.text, passage.section, passage.source, numbers
        )

    claim_numbers = numbers_in(part)
    extra_numbers = [claim_numbers - numbers_in(passage.text) for passage, _ in found]
    similarity = np.array([s for _, s in found])
    closest = int(similarity.argmax())

    backing = [
        i
        for i in range(len(found))
        if scores[i, 1] >= BACKS_AT_LEAST and similarity[i] >= ON_TOPIC_AT_LEAST
    ]
    matching = [i for i in backing if not extra_numbers[i]]
    if matching:
        return result(SUPPORTED, max(matching, key=lambda i: scores[i, 1]), "the policy says this")

    conflicting = [
        i
        for i in range(len(found))
        if scores[i, 0] >= CONFLICTS_AT_LEAST and similarity[i] >= SAME_TOPIC_AT_LEAST
    ]
    if conflicting:
        best = max(conflicting, key=lambda i: similarity[i])
        policy_numbers = numbers_in(found[best][0].text)
        reason = "the policy conflicts with this"
        if extra_numbers[best] and policy_numbers:
            wrong, right = (", ".join(sorted(n)) for n in (extra_numbers[best], policy_numbers))
            reason += f" (the answer says {wrong}; the policy passage has {right})"
        return result(CONTRADICTED, best, reason)

    if backing:
        best = max(backing, key=lambda i: scores[i, 1])
        missing = ", ".join(sorted(extra_numbers[best]))
        return result(NOT_SUPPORTED, best, f"the closest passage does not contain {missing}")
    if similarity[closest] < ON_TOPIC_AT_LEAST:
        return result(OFF_TOPIC, closest, "nothing in the policy is about this")
    return result(NOT_SUPPORTED, closest, "no policy passage says this")


def join_verdicts(verdicts: list[str]) -> str:
    if len(set(verdicts)) == 1:
        return verdicts[0]
    if SUPPORTED in verdicts:
        return PARTLY_SUPPORTED
    return CONTRADICTED if CONTRADICTED in verdicts else NOT_SUPPORTED


class Checker:
    def __init__(self, references: list[Path], judge=None, embedder=None, limit: int | None = 10):
        self.judge = judge or Judge()
        self.embedder = embedder or Embedder()
        self.limit = limit
        self.index = PolicyIndex.build(references, self.embedder)

    def check(self, answer: str, required_facts: list[str] = ()) -> Report:
        claims, skipped = split_answer(answer)
        parts = [(c, part) for c, claim in enumerate(claims) for part in split_parts(claim)]
        results: list[list[PartResult]] = [[] for _ in claims]
        if parts:
            vectors = self.embedder.embed([part for _, part in parts])
            found = [self.index.search(p, v, self.limit) for (_, p), v in zip(parts, vectors)]
            pairs = [(passage.text, p) for (_, p), f in zip(parts, found) for passage, _ in f]
            scores = self.judge(pairs).reshape(len(parts), -1, 3)
            for (c, part), f, s in zip(parts, found, scores):
                results[c].append(judge_part(part, f, s))
        report = Report(
            [ClaimResult(c, join_verdicts([r.verdict for r in rs]), rs) for c, rs in zip(claims, results)],
            skipped,
        )
        if required_facts:
            report.facts = self.find_facts(claims, list(required_facts))
        return report

    def find_facts(self, claims: list[str], facts: list[str]) -> dict[str, bool]:
        """The same judge the other way round: does any claim in the answer state this fact?"""
        if not claims:
            return {fact: False for fact in facts}
        texts = claims + ([" ".join(claims)] if len(claims) > 1 else [])
        scores = self.judge([(t, f) for f in facts for t in texts]).reshape(len(facts), -1, 3)
        return {
            fact: any(
                s[1] >= BACKS_AT_LEAST and numbers_in(fact) <= numbers_in(t)
                for t, s in zip(texts, row)
            )
            for fact, row in zip(facts, scores)
        }


# ---------------------------------------------------------------- the command line

def format_report(report: Report) -> str:
    lines = []
    for claim in report.claims:
        lines.append(f"{claim.verdict:17} {claim.text}")
        for part in claim.parts:
            if len(claim.parts) > 1:
                lines.append(f"{'':17} - {part.verdict}: {part.text}")
            lines.append(f"{'':17}   Why: {part.reason}")
            if part.verdict != OFF_TOPIC:
                lines.append(f'{"":17}   Closest policy text ({part.section}): "{part.evidence}"')
    lines += [f"{'COVERED' if there else 'MISSING':17} {fact}" for fact, there in report.facts.items()]
    lines += [f"{'(not a claim)':17} {sentence}" for sentence in report.skipped]
    return "\n".join(lines) or "(no claims found)"


def load_cases() -> dict:
    return json.loads((HERE / "cases.json").read_text(encoding="utf-8"))


def run_examples(checker: Checker) -> None:
    cases = load_cases()
    first = {}
    for case in cases["claims"]:
        first.setdefault(case["type"], case)
    for case in first.values():
        print(f"\n=== {case['type']} (expected {case['expect']})")
        print(format_report(checker.check(case["answer"])))
    case = cases["missing_facts"][0]
    print("\n=== missing fact")
    print(format_report(checker.check(case["answer"], list(case["facts"]))))
    case = cases["long_answers"][0]
    print(f"\n=== a whole answer (expected {', '.join(case['expect'])})")
    print(format_report(checker.check(case["answer"])))


def run_score(checker: Checker) -> None:
    cases = load_cases()
    counts: dict[str, dict[str, list[bool]]] = {}
    misses, false_supported = [], []
    for case in cases["claims"]:
        got = checker.check(case["answer"]).claims[0].verdict
        counts.setdefault(case["type"], {}).setdefault(case["split"], []).append(got == case["expect"])
        if got != case["expect"]:
            misses.append(f"{case['id']} ({case['split']}): {case['answer']} expected {case['expect']}, got {got}")
            if got == SUPPORTED:
                false_supported.append(case["id"])
    for case in cases["missing_facts"]:
        got = checker.check(case["answer"], list(case["facts"])).facts
        counts.setdefault("missing fact", {}).setdefault(case["split"], []).append(got == case["facts"])
        if got != case["facts"]:
            misses.append(f"{case['id']} ({case['split']}): {case['answer']} expected {case['facts']}, got {got}")
    for case in cases["long_answers"]:
        got = [c.verdict for c in checker.check(case["answer"]).claims]
        counts.setdefault("long answer", {}).setdefault(case["split"], []).append(got == case["expect"])
        if got != case["expect"]:
            misses.append(f"{case['id']} ({case['split']}): expected {case['expect']}, got {got}")

    totals = {"tune": [], "dev": [], "held-out": []}
    print(f"{'type':14}" + "".join(f"{name:>11}" for name in totals))
    for kind, splits in counts.items():
        cells = []
        for name in totals:
            hits = splits.get(name, [])
            totals[name] += hits
            cells.append(f"{sum(hits)} of {len(hits)}" if hits else "-")
        print(f"{kind:14}" + "".join(f"{cell:>11}" for cell in cells))
    cells = [f"{sum(hits)} of {len(hits)}" for hits in totals.values()]
    print(f"{'total':14}" + "".join(f"{cell:>11}" for cell in cells))
    print(f"\nWrongly called SUPPORTED: {', '.join(false_supported) or 'none'}")
    print("\nMisses:\n" + ("\n".join(misses) or "none"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Check an AI answer against a policy document.")
    parser.add_argument("--reference", type=Path, action="append", help="PDF, .txt or .md; repeat for more")
    parser.add_argument("--answer", type=Path, help="text file with the AI answer")
    parser.add_argument("--text", help="the AI answer itself, instead of a file")
    parser.add_argument("--fact", action="append", default=[], help="a fact the answer must state; repeat for more")
    parser.add_argument("--json", action="store_true", help="print JSON")
    parser.add_argument("--all-passages", action="store_true", help="judge every passage, without search")
    parser.add_argument("--score", action="store_true", help="score the labelled cases")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    has_answer = args.answer is not None or args.text is not None
    if args.answer is not None and args.text is not None:
        parser.error("use --answer or --text, not both")
    if not has_answer and (args.reference or args.fact or args.json):
        parser.error("give the answer to check with --answer or --text")

    references = args.reference or [HERE / "Support-Policy.pdf"]
    try:
        answer = args.answer.read_text(encoding="utf-8") if args.answer else args.text
        checker = Checker(references, limit=None if args.all_passages else 10)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if not has_answer:
        (run_score if args.score else run_examples)(checker)
        return 0
    report = checker.check(answer, args.fact)
    print(json.dumps(asdict(report) | {"ok": report.ok}, indent=2) if args.json else format_report(report))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
