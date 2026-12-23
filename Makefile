#!make
.PHONY: help test test/unit test/integration test/integration-production-read-only test/services test/factory-postgres test/unit/coverage coverage/html check/wheels fixtures/dialog-asks-base

.DEFAULT_GOAL := help

PYTEST := uv run --locked python -m pytest
TESTS := tests/ --ignore=tests/integration
INTEGRATION_TESTS := tests/integration
# One pytest-xdist worker per logical CPU; `make test/unit PYTEST_WORKERS=0` runs serially.
PYTEST_WORKERS ?= logical
# A checkout of the commit that the dialog asks' both-ways grid compares with, with its own synced environment.
DIALOG_ASKS_BASE ?=

help: ## Display this help message
	@echo "Usage: make [target]"
	@echo ""
	@echo "Available targets:"
	@echo "  \033[36mtest/unit\033[0m              Run unit tests"
	@echo "  \033[36mtest\033[0m                   Run unit tests (alias)"
	@echo "  \033[36mtest/integration\033[0m       Run integration + post-deploy tests"
	@echo "  \033[36mtest/integration-production-read-only\033[0m  Run the production GET-only smoke"
	@echo "  \033[36mtest/services\033[0m          Run the tests that need a local Redis or PostgreSQL"
	@echo "  \033[36mtest/unit/coverage\033[0m     Run unit tests with coverage"
	@echo "  \033[36mcoverage/html\033[0m          Generate HTML coverage report"
	@echo "  \033[36mcheck/wheels\033[0m           Check every shipped platform resolves to versions with wheels"
	@echo "  \033[36mfixtures/dialog-asks-base\033[0m  Recapture the dialog asks grid's base column (DIALOG_ASKS_BASE=<checkout>)"

test/unit: ## Run unit tests
	$(PYTEST) -n $(PYTEST_WORKERS) $(TESTS)

test: test/unit ## Run unit tests (alias)

test/integration: ## Run integration + post-deploy tests (skip themselves without a target)
	$(PYTEST) -v $(INTEGRATION_TESTS) -m "not production_read_only and not redis_service"

test/integration-production-read-only: ## Run only the production GET-only smoke
	$(PYTEST) -v tests/integration/test_production_read_only.py

test/services: ## Run the tests that need a local Redis or PostgreSQL (COWORK_TEST_REDIS_URL, COWORK_TEST_POSTGRES_URI)
	$(PYTEST) -v -rs tests/ -m "redis_service or postgres_service"

# CI's shards each pass their part of the selection (scripts/factory_postgres_shard.py).
FACTORY_POSTGRES_FILES ?= $(shell grep -v '^\#' tests/factory/postgres_selection.txt)
test/factory-postgres: ## Run the Factory tests tests/factory/postgres_selection.txt names on PostgreSQL (COWORK_TEST_POSTGRES_URI)
	COWORK_FACTORY_TEST_DATABASE=postgres $(PYTEST) -n $(PYTEST_WORKERS) -rs $(FACTORY_POSTGRES_FILES)

test/unit/coverage: ## Run unit tests with coverage
	$(PYTEST) -n $(PYTEST_WORKERS) --cov=cowork $(TESTS)

coverage/html: ## Generate HTML coverage report
	$(PYTEST) -n $(PYTEST_WORKERS) --cov=cowork $(TESTS) --cov-report=html

check/wheels: ## Check every shipped platform resolves to versions with wheels
	bash scripts/check_wheels_available.sh

# The grid and its driver run from a copy outside the checkout, through the checkout's own code and environment, and
# the new fixture replaces any other base column.
fixtures/dialog-asks-base: ## Recapture the dialog asks grid's base column in DIALOG_ASKS_BASE, a checkout of its base
	@test -n "$(DIALOG_ASKS_BASE)" || { echo "Set DIALOG_ASKS_BASE to a checkout of the grid's base commit."; exit 1; }
	set -e; scratch="$$(mktemp -d)"; trap 'rm -r -f -- "$$scratch"' EXIT; \
	mkdir -p "$$scratch/tests/factory"; touch "$$scratch/tests/__init__.py" "$$scratch/tests/factory/__init__.py"; \
	cp tests/factory/dialog_asks_grid.py tests/factory/claude_hook_driver.py "$$scratch/tests/factory/"; \
	out="tests/factory/fixtures/dialog_asks_base_$$(git -C "$(DIALOG_ASKS_BASE)" rev-parse --short=9 HEAD).json"; \
	PYTHONPATH="$$scratch" uv run --locked --directory "$(DIALOG_ASKS_BASE)" \
		python "$$scratch/tests/factory/dialog_asks_grid.py" "$(CURDIR)/$$out"; \
	for old in tests/factory/fixtures/dialog_asks_base_*.json; do [ "$$old" = "$$out" ] || rm -- "$$old"; done
