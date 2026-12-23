PY := .venv/bin/python
export PYTHONPATH := src

.PHONY: install data test serve search core docker container-test clean

install:          ## virtual environment with the exact package versions (Python 3.14)
	python3 -m venv .venv
	$(PY) -m pip install -q -r requirements-dev.txt -c constraints.txt
	$(PY) -m pip install -q --no-deps -e .     # adds the command .venv/bin/scicheck

data:             ## download SciFact and build the library of 5,183 papers
	$(PY) scripts/build_full.py

test:             ## all tests, offline, no key needed
	$(PY) -m pytest -q

serve:            ## the page on http://127.0.0.1:8000; without a key it still finds the core sentences
	$(PY) -m uvicorn scicheck.api:app --port 8000 --no-access-log

search:           ## are the right papers found? training and dev claims, offline
	$(PY) -m scicheck.evaluate search

core:             ## is the core sentence found? all rankings and cuts, and the floor, offline (writes results/v2/core.json)
	$(PY) -m scicheck.evaluate core

docker:           ## the image with library, embedding model and all vectors; the first build takes many minutes
	docker build -t scicheck .

container-test:   ## start the image like AWS Lambda would and check it end to end
	bash scripts/container_test.sh scicheck

clean:            ## keeps results/
	rm -rf .cache build .pytest_cache
