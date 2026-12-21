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

The first run downloads two models (about 380 MB). Later runs use the saved copies.

## Commands

```
uv run check.py            # run the examples
uv run pytest              # run the tests
uv run check.py --score    # score all 94 labelled cases
uv run check.py --reference policy.pdf --answer answer.txt    # check your own files
```

Add `--fact "..."` for something the answer must state, or `--json` for JSON output.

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

A claim can also be `OFF_TOPIC`, when nothing in the policy is about it.

## Architecture

```
  Policy (PDF, .txt, .md)              AI answer
            |                              |
            v                              v
  Cut into sentences,            Split into claims, and
  embed, save the index          "A, and we B" into parts
            |                              |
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
          Rules: numbers must match, and a            check.py
          conflict must be on the same topic
                           |
                           v
          Verdict + policy text + reason
```

## How it works

1. **Read.** The policy becomes one passage per sentence. A bullet is joined to the line that introduces it.
2. **Split.** The answer becomes claims. Greetings and questions are skipped, and the report lists them.
3. **Search.** Each claim gets its 10 closest passages. This policy is short enough to check in full; search is there for longer ones.
4. **Judge.** The model reads each passage with the claim. It is a small classifier, not an LLM.
5. **Decide.** Plain rules in `judge_part` turn the scores into a verdict.

Required facts use the same judge the other way round: does the answer state this fact?

## Results

The policy is made up, and I labelled every case by hand. The 36 held-out cases were scored once, after the thresholds were set.

| Type | Held-out | Type | Held-out |
|---|---|---|---|
| Stated directly | 4 of 4 | Reversed meaning | 3 of 4 |
| Reworded | 1 of 4 | Too strong | 2 of 4 |
| Invented | 4 of 4 | Half right | 3 of 4 |
| Wrong number | 3 of 4 | Off topic | 4 of 4 |
| Missing fact | 4 of 4 | **Total** | **28 of 36** |

An earlier held-out set exposed a bug in my search ranking. I fixed it, moved those cases to development and wrote these 36 new ones.

## Where it gets it wrong

- **It approves some bad claims.** This happened in 3 of the 36, for example "Certificates are refundable". A person should still look at each answer.
- **It rejects many reworded true claims.** "There is no support at weekends" fails, although the policy says Monday to Friday.
- **It cannot do arithmetic.** It does not know that 15 is under 18.
- **It reads one policy sentence at a time.** So a claim that needs two can fail.

The 13 cases it gets wrong are marked `known_failure` in `cases.json`, each with a reason.

## What I would change

I would replace the judge, since most misses come from it. Two larger models of the same family did no better, so I would try an LLM for the claims the small model is unsure about.
