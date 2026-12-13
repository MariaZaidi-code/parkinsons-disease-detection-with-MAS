.PHONY: install install-backend install-frontend lint test demo eval-train eval run-backend run-frontend clean

PY=python
PIP=pip
NPM=npm
BASE=$(shell pwd)
BACKEND=$(BASE)/backend
FRONTEND=$(BASE)/frontend

install: install-backend install-frontend

install-backend:
	cd $(BACKEND) && $(PIP) install -r requirements.txt

install-frontend:
	cd $(FRONTEND) && $(NPM) install

lint:
	cd $(BACKEND) && $(PY) -m ruff check app tests 2>/dev/null || true
	cd $(FRONTEND) && $(NPM) run lint 2>/dev/null || true

test:
	cd $(BACKEND) && $(PY) -m pytest -q

demo:
	cd $(BACKEND) && $(PY) -m app.demo

eval-train:
	cd $(BACKEND) && $(PY) -m app.ml.train

eval:
	cd $(BACKEND) && $(PY) -m app.eval.run_eval

run-backend:
	cd $(BACKEND) && $(PY) -m uvicorn app.api:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	cd $(FRONTEND) && $(NPM) run dev

clean:
	rm -rf $(BACKEND)/__pycache__ $(FRONTEND)/node_modules $(BASE)/.llm_cache $(BASE)/models $(BASE)/reports
