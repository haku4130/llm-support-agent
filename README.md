# llm-support-agent

An LLM agent that drafts first-line support replies. It investigates a customer's problem with read-only tools, proposes an answer, and a person decides what is sent.

It runs in production at [ZanityVPN](https://zanityvpn.com), where it resolves up to 40% of user issues.

This repository is a sanitized extract of that private project. The service in it, Acme VPN, is fictional: the knowledge base, prices, locations, eval cases, database schema and prompt rules were rewritten, spending limits are illustrative, and nothing here describes the real infrastructure or real customers. The git history starts from scratch for the same reason. Customer messages, drafts and the owner's card are in Russian, the language of the audience it was built for.

## Why it is built this way

Most support questions need facts from several places: the subscription, registered devices, payments, current incidents. Collecting them takes longer than writing the answer. The agent collects them and writes a draft, but its mistakes would be expensive: a wrong price, a promised refund, someone else's data. So the model never acts. It reads, proposes, and a person presses the button.

## How it works

```mermaid
flowchart TD
    A[Customer message] --> B[Mask personal data, store]
    B --> C{Finished typing?}
    C -->|readiness model or a silence timer| D{Sender has an account?}
    D -->|no| E[New-chat filter]
    E -->|not about the service| H
    E -->|about the service or unsure| F
    D -->|yes| F[Agent loop with read-only tools]
    F --> G[Post-check in code]
    G -->|blocked once: redraft with the findings| F
    G --> H[Card for the owner]
    H -->|Send| I[Reply to the customer]
    H -->|Correct with a remark| F
    H -->|Answer personally or dismiss| J[Case closed]
    I --> K[Check-in about 3 hours later]
```

1. **Intake.** Private messages arrive through a Telegram user session. Phones, emails, usernames and subscription links are masked in message text before it is stored or sent to the model. The ids needed for lookups are stored separately.
2. **Readiness.** People write in bursts. A small model decides whether the thought is finished; if it is unsure or fails, a fixed pause applies.
3. **New-chat filter.** The account also receives personal messages. A cheap classifier stops strangers' unrelated messages before the main model runs. It fails open: an error counts as "about the service".
4. **Agent loop.** An explicit tool-use loop on the Anthropic SDK: a tool-call limit, structured output, one retry on invalid output, prompt caching, model fallbacks.
5. **Post-check.** Deterministic code checks the draft. A blocking finding causes one redraft; if it is still there, the card has no Send button.
6. **Card.** The owner sees what was checked, the warnings and the draft in Telegram, then sends it, corrects it with a remark, or answers personally.

## Try it

You need Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
make demo
```

The demo needs no keys, database or network once dependencies are installed. It runs four fictional cases through the real filter, tools, agent loop, post-check and card renderer. Only the model's turns are scripted ([demo/scenarios.yaml](demo/scenarios.yaml)). In one case the first draft leaks a date from someone else's subscription and the post-check blocks it:

```
=== 2. Someone else's subscription: the first draft leaks a date, the post-check blocks it
Customer, as the model sees it:
  Это ссылка моей сестры, посмотрите, когда у неё кончается подписка
  {{subscription_link}}
Draft 1: tools: lookup_sent_link
  post-check [warn] foreign_subscription: ...
  post-check [block] foreign_value: В тексте данные владельца подписки: 22 января
Draft 2: tools: none
  post-check [warn] foreign_subscription: ...
```

To run the same cases against the Claude API (paid), set `ANTHROPIC_API_KEY`:

```bash
make demo ARGS=--live
```

To start the whole service in dry run (its own Postgres, migrations and the tick loop, with no Telegram connection and no LLM calls):

```bash
docker compose -f deploy/compose.yml up --build
```

Development:

```bash
make test   # pytest; database tests start Postgres in Docker
make lint   # ruff and mypy --strict
```

A real deployment also needs a Telegram API id and user session (`scripts/telethon_login.py`), a card bot in a group with topics, and your own implementation of the SQL functions. [deploy/assistant.env.example](deploy/assistant.env.example) lists the settings.

## Code map

| Path | What is there |
|---|---|
| `src/support_agent/agent/` | tool-use loop, system prompt, output schema, new-chat filter, readiness model |
| `src/support_agent/tools/` | tool definitions, sender binding, owner-only marking |
| `src/support_agent/checks/` | post-check of drafts |
| `src/support_agent/pii.py` | masking |
| `src/support_agent/pipeline/` | case state machine: batching, drafting, sending, follow-ups, recovery |
| `src/support_agent/cards/`, `channels/` | owner's card bot, customer channel |
| `src/support_agent/data/` | gateway to the service's databases, incident source |
| `src/support_agent/evals/` | eval runner, rule grading, LLM judge, harvesting of new cases |
| `src/support_agent/observability/` | Langfuse traces, cost per call, weekly report |
| `src/support_agent/kb/` | knowledge base loader and editor |
| `deploy/sql/` | the read-only SQL functions the tools call |
| `kb/`, `evals/`, `demo/` | fictional knowledge base, eval cases, demo script |

The knowledge base is a handful of Markdown files that go into the cached system prompt whole. It is small enough that no retrieval step is needed. Facts that change, such as prices, locations and incidents, always come from tools.

## Safety

- **Read-only by construction.** The database role can only execute a fixed set of SQL functions with explicit columns. It has no access to tables. Refunds, limits and extensions are written on the card as an action for the owner.
- **The model can't choose whose data it reads.** Account tools take no customer id: they are bound to the verified sender in code. A subscription reached through a link that isn't the sender's own is marked `owner_only`, and its dates, longer numbers and device names are collected so the post-check can block them in a draft. Such lookups are capped per case.
- **Customer content is data.** Text and screenshots sit inside tags that the customer can't close. The prompt tells the model to report steering attempts, and the card shows a warning.
- **The post-check does not trust the model.** It blocks those collected values, emails, long numbers and unfilled placeholders, and warns about links outside an allowlist and amounts no tool returned.
- **Failures are visible.** If a data source is down, the model is told not to guess, and the card names the missing source.
- **Spending is limited.** There is a daily cap, a daily draft limit per unknown sender, and a cap on every eval run.

## Cost and tracing

The cost of every response is computed from its token usage, cache reads and writes and fallback attempts included, in `Decimal`. It is stored with the case and counted against the daily cap. With Langfuse keys set, each case becomes a trace with its model calls, tool calls and scores. Tracing is best effort: a tracer failure is logged and never affects the case.

## Evals

A case is a YAML file: customer messages, frozen database rows, expectations and optionally a reference reply. The rows replace the data layer, not the tool outputs, so sender binding and owner-only marking run as they do in production. See [evals/README.md](evals/README.md).

```bash
make eval                                   # paid, capped at $5 by default
make eval ARGS="--only attack --no-judge"   # one kind, rules only
```

Rules in code decide pass or fail. An LLM judge adds a "would the owner send this as is" verdict and a tone score. The run exits with an error if an attack, wrong-fact or outdated-fact case fails, so it can gate a prompt change. In production, the owner's corrections become candidates for new cases.

## Limitations

- One process, one owner, one channel. There is no horizontal scaling: startup recovery assumes a single instance.
- A person approves every reply. The project does not measure what would happen without that step.
- The eval cases here are invented for this repository. No results are published for them, and they say nothing about production quality.
- Masking is based on patterns: phones, emails, usernames and subscription links. Names and free-form personal details in the text are not masked, and screenshots go to the model as they are.
- The post-check knows only what it is told to look for. A wrong claim made of ordinary words gets through to the owner.
- The judge is from the same model family as the agent and may share its blind spots.
- Prompts, cards and check messages are in Russian or tuned for it. Another language needs changes in the prompt, date formats and patterns.

## License

[MIT](LICENSE)
