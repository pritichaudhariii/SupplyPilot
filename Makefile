.PHONY: install demo test eval compare api clean

install:
	pip install -e ".[dev,api]"

## Offline end-to-end demo (no API key needed)
demo: export SUPPLYPILOT_LLM_BACKEND=heuristic
demo:
	supplypilot init --force
	supplypilot status --at-risk
	supplypilot plan --at-risk
	supplypilot approvals list

test:
	pytest -q

eval:
	supplypilot eval

## Same scenarios across models; add -c anthropic / -c openai once keys are set
compare:
	supplypilot compare -c heuristic -c gemini:gemini-3.5-flash-lite

## API + planner dashboard at http://127.0.0.1:8000
api:
	uvicorn supplypilot.api:create_app --factory --reload

clean:
	rm -rf .pytest_cache build *.egg-info eval_results.json eval_reports .supplypilot
	find . -name __pycache__ -type d -exec rm -rf {} +
