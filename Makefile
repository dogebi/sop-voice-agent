.PHONY: install test run smoke docker

install:
	python -m venv .venv
	.venv/Scripts/pip install -e ".[dev]" || .venv/bin/pip install -e ".[dev]"

test:
	.venv/Scripts/pytest || .venv/bin/pytest

run:
	.venv/Scripts/uvicorn app.server:app --port 8000 || .venv/bin/uvicorn app.server:app --port 8000

smoke:
	.venv/Scripts/python scripts/smoke_call.py --no-wav || .venv/bin/python scripts/smoke_call.py --no-wav

docker:
	docker build -t sop-voice-agent .
