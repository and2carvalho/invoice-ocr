.PHONY: install test lint types synthetic benchmark gate docker validate-local
install:
	uv sync --locked --extra dev
test:
	uv run --no-sync pytest
lint:
	uv run --no-sync ruff check src scripts tests
types:
	uv run --no-sync mypy src
synthetic:
	uv run --no-sync python scripts/generate_synthetic_invoices.py
benchmark: synthetic
	uv run --no-sync python scripts/benchmark.py --csv-dir examples/synthetic-invoices
gate:
	uv run --no-sync python scripts/public_release_gate.py
docker:
	docker compose -f docker/docker-compose.yml up --build

validate-local: gate lint types test synthetic
	uv run --no-sync python scripts/smoke_cli.py
