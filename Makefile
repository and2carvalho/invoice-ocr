.PHONY: install test synthetic benchmark gate docker validate-local
install:
	python -m pip install -e '.[dev]'
test:
	python -m pytest
synthetic:
	python scripts/generate_synthetic_invoices.py
benchmark: synthetic
	python scripts/benchmark.py --csv-dir examples/synthetic-invoices
gate:
	python scripts/public_release_gate.py
docker:
	docker compose -f docker/docker-compose.yml up --build

validate-local: gate test synthetic
	invoice-ocr extract examples/synthetic-invoices/chunk_001/notas/demo_000.jpg
