# doomma — common commands. Run `make` (or `make help`) to list every target.

VENV ?= .venv
PY := $(VENV)/bin/python
RUFF := $(VENV)/bin/ruff
MYPY := $(VENV)/bin/mypy
PYTEST := $(VENV)/bin/pytest
COMPOSE := docker compose

.DEFAULT_GOAL := help
.PHONY: help setup up start down teardown build rebuild-agent logs ps config \
	lint format format-check typecheck test coverage check \
	behavior-probe dashboard-probe gif reel webgif clean

help: ## List available targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN{FS=":.*## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

# ── Local dev environment ──────────────────────────────────────────────────
setup: ## Create .venv and install the package + dev + runtime deps (needs uv)
	uv venv --python 3.11 $(VENV)
	uv pip install --python $(PY) -e . --group dev
	uv pip install --python $(PY) -r agent/requirements.txt -r dashboard/requirements.txt

# ── Quality gates (no Docker/model needed) ─────────────────────────────────
format: ## Format all code (ruff)
	$(RUFF) format .

format-check: ## Check formatting without writing changes (ruff)
	$(RUFF) format --check .

lint: ## Lint all code (ruff)
	$(RUFF) check .

typecheck: ## Type-check the services (mypy --strict)
	$(MYPY)

test: ## Run the test suite (pytest)
	$(PYTEST)

coverage: ## Run tests with a coverage report
	$(PYTEST) --cov=doomma --cov=actions --cov-report=term-missing

check: format-check lint typecheck test ## Run every quality gate

# ── Docker stack ───────────────────────────────────────────────────────────
up: ## Build and start the full stack (detached)
	$(COMPOSE) up --build -d

start: up ## Alias for `up`

down: ## Stop and remove the stack
	$(COMPOSE) down

teardown: down ## Alias for `down`

build: ## Build all images
	$(COMPOSE) build

rebuild-agent: ## Rebuild and recreate just the agent
	$(COMPOSE) build agent && $(COMPOSE) up -d agent

logs: ## Follow logs from all services
	$(COMPOSE) logs -f

ps: ## Show container status
	$(COMPOSE) ps

config: ## Validate the compose file
	$(COMPOSE) config --quiet && echo "compose OK"

# ── Health probes (stack must be up) ───────────────────────────────────────
behavior-probe: ## Check the agent is actually playing
	$(COMPOSE) exec -T agent python -m doomma.probes.behavior

dashboard-probe: ## Check the dashboard delivers frames + telemetry
	$(COMPOSE) exec -T agent python -m doomma.probes.dashboard

# ── Capture artifacts (stack must be up) ───────────────────────────────────
gif: ## Capture the dashboard-playback GIF
	scripts/capture_demo_gif.sh

reel: ## Capture the vertical, scored MP4 reel
	scripts/capture_reel.sh

webgif: ## Capture a GIF of the real dashboard webpage
	scripts/capture_webpage_gif.sh

# ── Housekeeping ───────────────────────────────────────────────────────────
clean: ## Remove tooling caches and capture artifacts (keeps media/)
	rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
