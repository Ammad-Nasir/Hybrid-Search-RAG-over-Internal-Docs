.PHONY: install index eval report test serve all
install:  ; pip install -r requirements.txt
index:    ; python -m rag.ingest && python -m rag.indexing --strategy all
eval:     ; python eval/build_eval_set.py && python eval/run_eval.py && python eval/verifier_test.py && python eval/report.py
test:     ; python -m pytest -q tests
serve:    ; uvicorn rag.api:app --host 0.0.0.0 --port 8000
all: index eval test
