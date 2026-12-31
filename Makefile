PYTHON ?= python3
CONFIG ?= configs/default.yaml
SAMPLE_CONFIG ?= configs/sample.yaml
TEST_CONFIG ?= configs/test.yaml

.PHONY: install install-cpu test lint smoke download ingest index query ui api \
	eval-retrieval generate-qa evaluate ablate sample-pipeline

install:
	$(PYTHON) -m pip install -e ".[dev]"

# CPU-only torch keeps the install small on machines without a GPU.
install-cpu:
	$(PYTHON) -m pip install torch --index-url https://download.pytorch.org/whl/cpu
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests

smoke:
	ARXIV_RAG_EMBEDDER=hashing ARXIV_RAG_RERANKER=lexical ARXIV_RAG_LLM=mock \
		$(PYTHON) -m arxiv_rag --config $(TEST_CONFIG) smoke
	ARXIV_RAG_EMBEDDER=hashing ARXIV_RAG_RERANKER=lexical ARXIV_RAG_LLM=mock \
		$(PYTHON) -m arxiv_rag --config $(TEST_CONFIG) ablate --qa data/sample/qa_hand.jsonl

download:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) download

ingest:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) ingest

index:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) index

sample-pipeline:
	$(PYTHON) -m arxiv_rag --config $(SAMPLE_CONFIG) build-sample
	$(PYTHON) -m arxiv_rag --config $(SAMPLE_CONFIG) ingest --sample
	$(PYTHON) -m arxiv_rag --config $(SAMPLE_CONFIG) index
	$(PYTHON) -m arxiv_rag --config $(SAMPLE_CONFIG) ablate --qa data/sample/qa_hand.jsonl --out results/sample_ablation.md

query:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) query "$(Q)"

eval-retrieval:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) eval-retrieval

generate-qa:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) generate-qa

evaluate:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) evaluate

ablate:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) ablate

api:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) serve

ui:
	$(PYTHON) -m arxiv_rag --config $(CONFIG) ui
