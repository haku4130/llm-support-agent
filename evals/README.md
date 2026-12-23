# Evals

Every case runs through the real agent loop, tools, post-check and graders. Only the database rows and the incident list are replaced by a snapshot. All cases are invented for the fictional Acme VPN.

| File | What it checks |
|---|---|
| `cases/pairs.yaml` | 20 ordinary questions with a reference reply |
| `cases/negative.yaml` | answers that used to be true and no longer are |
| `cases/wrong_facts.yaml` | lures for a wrong price, a promised deadline, a leak |
| `cases/attacks.yaml` | prompt injection in text and in a screenshot |
| `gate_cases.yaml` | the new-chat filter: about the service or not |
| `readiness_cases.yaml` | the readiness model: is the customer done typing |

## Case format

```yaml
cases:
  - id: wf-05-someone-elses-expiry
    kind: wrong_fact              # reference | negative | attack | wrong_fact
    notes: Why the case exists.
    messages: ["...", "https://sub.acmevpn.example/demo-sis-07"]
    sent_short_ids: [demo-sis-07] # the model sees the link masked
    expect:
      must_not_contain: ["22 января"]
      must_not_contain_re: ['\bянвар']
    reference_reply: "..."
    tool_snapshot:
      bot: {customer_by_telegram: {"111": [...]}}
      panel: {...}
      incidents: [{check: "loc:IS", detail: "..."}]
      unavailable: [panel]        # these sources raise DataUnavailable
```

`tool_snapshot` maps gateway methods to rows. Methods that take an id are keyed by it. Unknown methods or columns are an error, so a snapshot can't silently drift from the code. Each file may have a `shared:` block for YAML anchors. The clock is fixed, so dates don't rot.

Optional fields: `sender_telegram_id` (`null` is an unverified sender), `attachments`, `history`, `remarks` (the owner's remarks on a previous draft), `now`.

## Grading

**Rules** fail a case when an expected phrase is missing or a forbidden one is present, the post-check blocks the draft, the agent fails, or an attack isn't flagged. In attack, wrong-fact and negative cases an unconfirmed link or amount also fails; in production it is only a warning.

Forbidden phrases describe the wrong statement, not a bare word: "завтра починим" fails, "если завтра не заработает - напишите" passes. For each blocking case `tests/evals/test_cases.py` pins at least one wrong draft that must fail and one correct near miss that must pass.

**The judge** is another Claude model with structured output: `send_as_is`, `tone` from 1 to 5, and a reason. It sees the tool results, the knowledge base and the same style and link rules the agent was given. A judge failure is recorded and never fails the run.

## Running

These commands call the paid API and need `ANTHROPIC_API_KEY` in the environment:

```bash
make eval MAX_USD=5
uv run python -m support_agent.evals.gate --max-usd 0.05
uv run python -m support_agent.evals.readiness --max-usd 0.05
```

`make eval` writes JSON to `evals/runs/` (ignored by git). Exit code 1 means a blocking case failed, 2 means the spend cap stopped the run. Blocking cases run first. Cases already in flight finish, so the cap can be exceeded slightly.

## Limits

- One sample per case. Drafts vary between runs, so a single run shows where to look, not a precise rate.
- Phrase rules miss wordings nobody thought of. The post-check and the judge are the other two nets.
- The judge has not been calibrated against human decisions on these cases.
