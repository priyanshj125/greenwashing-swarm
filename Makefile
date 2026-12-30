.PHONY: run test eval docker

run:
	uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

test:
	pytest -v

eval:
	python3 -m evaluation.run_eval

docker:
	docker compose up --build
