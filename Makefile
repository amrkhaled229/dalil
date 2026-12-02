.DEFAULT_GOAL := help

# The TypeScript originals the normaliser was ported from (a sibling checkout by default).
FORGEIT3D_DIR ?= ../ForgeIt3D

.PHONY: help setup lint fmt test check fixtures

help: ## List the available commands
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-10s %s\n", $$1, $$2}'

setup: ## Install dependencies and the git pre-commit hooks
	uv sync
	uv run pre-commit install

lint: ## Check lint and formatting
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Fix lint issues and format the code
	uv run ruff check --fix .
	uv run ruff format .

test: ## Run the tests
	uv run pytest

check: lint test ## Lint and test, as CI does

fixtures: ## Regenerate the normaliser golden fixtures from the TypeScript originals (needs Node 23.6+)
	node scripts/make_normaliser_fixtures.mjs \
		$(FORGEIT3D_DIR) \
		tests/fixtures/normaliser_inputs.json \
		tests/fixtures/normaliser_golden.json
