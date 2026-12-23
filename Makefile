.PHONY: demo test lint eval

MAX_USD ?= 5

# Offline, fictional data. make demo ARGS=--live calls the paid API.
demo:
	uv run python -m support_agent.demo $(ARGS)

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src tests scripts

# Paid: calls the Claude API. Extra flags via ARGS, e.g. make eval ARGS="--only attack --no-judge"
eval:
	uv run python -m support_agent.evals.run --cases evals/cases \
		--out evals/runs/$$(date -u +%Y%m%dT%H%M%SZ).json --max-usd $(MAX_USD) $(ARGS)
