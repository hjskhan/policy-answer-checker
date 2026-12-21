# Policy answer checker

Give it a policy document and an AI answer. It says which claims in the answer the policy supports, and shows the policy text behind each verdict. It runs on your machine, with no API key.

## Set up

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs Python 3.12 and the packages for you.

   ```
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

   # macOS or Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Open a new terminal, get the code and run the examples:

   ```
   git clone https://github.com/hjskhan/policy-answer-checker.git
   cd policy-answer-checker
   uv run check.py
   ```

The first run downloads two models (about 380 MB) and checks them against the SHA-256 sums pinned in `search.py`. Later runs use the saved copies.

## Commands

```
uv run check.py            # run the examples
uv run pytest              # run the tests
uv run check.py --score    # score all 94 labelled cases
uv run check.py --reference policy.pdf --answer answer.txt    # check your own files
```

Add `--fact "..."` for something the answer must state, or `--json` for JSON output. The exit code is 0 only when every claim is supported and every fact is present.

The passage index for a policy is saved under `.index/` so the next run is fast. That file holds the policy text. Pass `--no-cache` to keep it off the disk, or set `POLICY_CHECKER_CACHE` to a folder of your choice.

## Example

```
uv run check.py --text "Hi there! Certificates do not expire. Deletion requests are completed within 30 days. You can cancel at any time from your account page, and we will refund the unused days. Students get a 15% discount." --fact "Invoices are kept for 10 years."
```

```
SUPPORTED         Certificates do not expire.
                    Why: the policy says this
                    Closest policy text (Certificates): "Certificates do not expire."
CONTRADICTED      Deletion requests are completed within 30 days.
                    Why: the policy conflicts with this (the answer says 30; the policy passage has 45)
                    Closest policy text (Access, correction and deletion): "Deletion requests are completed within 45 days."
PARTLY_SUPPORTED  You can cancel at any time from your account page, and we will refund the unused days.
                  - SUPPORTED: You can cancel at any time from your account page
                    Why: the policy says this
                    Closest policy text (Subscriptions): "You can cancel at any time from your account page."
                  - CONTRADICTED: we will refund the unused days.
                    Why: the policy conflicts with this
                    Closest policy text (Subscriptions): "We do not give partial refunds for unused time."
NOT_SUPPORTED     Students get a 15% discount.
                    Why: no policy passage says this
                    Closest policy text (Refunds): "You may request a full refund within 14 days of purchase if you have completed less than 20% of the course."
MISSING           Invoices are kept for 10 years.
(not a claim)     Hi there!
```

A claim can also be `OFF_TOPIC`, when nothing in the policy is about it. An answer with no claims at all, such as a bare greeting, gets `NO_CLAIMS` and a non-zero exit code. The checker fails closed: nothing checkable is not a pass.

## Architecture

```
  Policy (PDF, .txt, .md)              AI answer
            |                              |
            v                              v
  Cut into sentences,            Strip markdown, split into
  embed, save the index          claims, and "A, and we B"
            |                    into parts
            +--------------+---------------+
                           v
          Search: 10 closest passages per part        search.py
          (by meaning and by keyword)
                           |
                           v
          Judge: a small language inference model     check.py
          backs it / conflicts / says nothing
                           |
                           v
          Rules: numbers and absolutes must match,    check.py
          and the closest passage has the final say
                           |
                           v
          Verdict + policy text + reason
```

## Models

The checker does not use an LLM and does not call any LLM API, so there is no API key and no cost per check. It uses two small open models from Hugging Face, and both run on your CPU through ONNX Runtime. Your policy and answers stay on your machine:

| Job | Model |
|---|---|
| Search: find the closest policy passages | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Judge: does a passage back the claim or conflict with it | [cross-encoder/nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) |

## How it works

1. **Read.** The policy becomes one passage per sentence. A bullet is joined to the line that introduces it.
2. **Split.** The answer becomes claims. List markers, headings, links and bold are stripped first. Greetings, sign-offs and questions are skipped, and the report lists them. A sentence that appears twice is judged once.
3. **Search.** Each claim gets its 10 closest passages. This policy is short enough to check in full; search is there for longer ones.
4. **Judge.** The model reads each passage with the claim. It is a small classifier, not an LLM.
5. **Decide.** Plain rules in `judge_part` turn the scores into a verdict:
   - A number in the claim must appear in the passage. Number words count too, so "fifteen percent" is 15%.
   - An absolute in the claim ("at any time", "always", "guarantee", "immediately", "all", "every") must appear in the passage too. Otherwise the claim promises more than the policy does.
   - When one passage backs the claim and another conflicts with it, the passage closer in meaning to the claim wins. Before this rule, "Accounts may be shared" came out as supported because a loosely related sentence about emailing us backed it, even though the closest sentence said accounts may not be shared.

Required facts use the same judge the other way round: does the answer state this fact?

## Results

The policy is made up, and I labelled every case by hand. The 36 held-out cases were scored once after the thresholds were set, and the result was 28 of 36. I then changed the decision rules (the absolutes rule and the closest-passage rule) with the held-out misses in view, so the numbers below are no longer a clean one-shot test. Treat them as a development score. The thresholds themselves did not change.

| Type | Held-out | Type | Held-out |
|---|---|---|---|
| Stated directly | 4 of 4 | Reversed meaning | 4 of 4 |
| Reworded | 1 of 4 | Too strong | 3 of 4 |
| Invented | 4 of 4 | Half right | 3 of 4 |
| Wrong number | 3 of 4 | Off topic | 4 of 4 |
| Missing fact | 4 of 4 | **Total** | **30 of 36** |

The number that matters for a guardrail is the precision of SUPPORTED: when the checker passes a claim, how often is it right? On the held-out cases it is 5 of 6. The one false pass is "Gift cards are non-refundable, but you can exchange them for a course", where the judge backs the second half with the refund rule. `--score` prints precision and recall for every verdict.

To keep the held-out cases useful, `pytest` runs only the tune and dev cases. The held-out cases are scored by `--score` alone, so fixing a red test never means tuning against them.

## Where it gets it wrong

- **It still approves some bad claims.** One of the 36 held-out cases, the gift card one above. A person should still look at each answer.
- **It rejects many reworded true claims.** "There is no support at weekends" fails, although the policy says Monday to Friday. Three of four reworded held-out cases fail this way.
- **It cannot do arithmetic.** It does not know that 15 is under 18, or that 7:00 is before 9:00.
- **It reads one policy sentence at a time.** So a claim that needs two can fail.
- **Vague claims pass.** "Deletion requests are completed quickly" is supported by "within 45 days". A claim with no number and no absolute has nothing for the rules to catch.
- **Sign-offs are a list.** The skipped greetings and sign-offs come from a regex and a list of 43 examples in `cases.json`. A new phrasing becomes a NOT_SUPPORTED claim until it is added.

The 11 cases it gets wrong are marked `known_failure` in `cases.json`, each with a reason.

## What I would change

I would replace the judge, since most misses come from it. Two larger models of the same family did no better, so I would try an LLM for the claims the small model is unsure about, and keep the rules as a floor under it. Before that, I would write a fresh held-out set, since this one has now been looked at.

## License

MIT, see `LICENSE`.
