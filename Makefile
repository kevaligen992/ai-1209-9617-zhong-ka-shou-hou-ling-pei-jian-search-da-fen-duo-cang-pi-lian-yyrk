.PHONY: test demo bench fault-replay serve clean

PYTHONPATH := src

test:
	PYTHONPATH=$(PYTHONPATH) python3 -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) python3 -m truckpart_rank_norm.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) python3 -m truckpart_rank_norm.cli bench --items 400

fault-replay:
	PYTHONPATH=$(PYTHONPATH) python3 -m truckpart_rank_norm.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) python3 -m truckpart_rank_norm.cli serve --host 0.0.0.0 --port 8000

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist *.egg-info
