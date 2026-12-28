.PHONY: install train drift serve test
install:
	pip install -r requirements.txt
train:
	python -m churnops train
drift:
	python -m churnops drift
serve:
	python -m churnops serve
test:
	python -m pytest -q
