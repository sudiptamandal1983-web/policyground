.PHONY: install test eval compare sweep serve docker preview eval-real eval-judge label agreement

install:
	pip install -e ".[dev]"

test:
	ruff check src tests && pytest -q

eval:
	python -m policyground.eval.runner

compare:
	python -m policyground.eval.runner --compare as_of
	python -m policyground.eval.runner --compare retrieval
	python -m policyground.eval.runner --compare chunking

sweep:
	python -m policyground.eval.runner --sweep

serve:
	uvicorn policyground.api:app --reload

docker:
	docker build -t policyground:dev . && docker run --rm -p 8000:8000 policyground:dev

preview:
	python scripts/preview_sections.py data/corpus_real

eval-real:
	PG_CORPUS_DIR=data/corpus_real python -m policyground.eval.runner --golden data/golden/golden_real_v0.jsonl --no-gate

eval-judge:
	PG_CORPUS_DIR=data/corpus_real python -m policyground.eval.runner --golden data/golden/golden_real_v0.jsonl --no-gate --judge

label:
	python scripts/label_answers.py

agreement:
	python scripts/judge_agreement.py
