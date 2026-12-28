# Mandatory profiles never inherit provider credentials or extra Go build tags.
ifneq ($(MAKECMDGOALS),test-live)
unexport $(filter OPENAI_%,$(.VARIABLES))
unexport OPENAI_API_KEY JINA_API_KEY GEMINI_API_KEY COHERE_API_KEY VOYAGE_API_KEY
unexport RAGY_LIVE_PROVIDERS RAGY_LIVE_GEMINI RAGY_PROVIDER_SMOKE RAGY_GEMINI_IMAGE
ifneq ($(MAKECMDGOALS),live-list)
unexport COHERE_RERANK_MODEL
unexport JINA_DENSE_MODEL
unexport GEMINI_DENSE_MODEL
endif
endif
export GOWORK := off
MODULES := $(sort $(patsubst ./%,%,$(shell find . -type d \( -name '.*' ! -name '.' -o -name vendor \) -prune -o -type f -name go.mod -exec dirname {} \;)))

.PHONY: test test-integration test-e2e test-live cover bench fuzz
.PHONY: lint fix modules live-list
.PHONY: release-patch release release-inspect release-resume release-finish release-abandon vuln

# Report discovery and preserve Go JSON events, including skip reasons.
test test-integration test-e2e vuln cover bench fuzz:
	@for module in $(MODULES); do \
		printf '\n[%s] %s\n' "$@" "$$module"; \
		(cd "$$module" && python3 "$(CURDIR)/scripts/check.py" "$@") || exit $$?; \
	done

# One explicit probe outside all release profiles.
test-live live-list:
	@python3 scripts/live.py $@

# Check formatting and lint without modifying files.
lint:
	@golangci-lint config verify
	@for module in $(MODULES); do \
		printf '\n[lint] %s\n' "$$module"; \
		(cd "$$module" && golangci-lint fmt --diff && golangci-lint run --allow-serial-runners ./...) || exit $$?; \
	done

# Apply Go fixes, formatting and automatic lint fixes.
fix:
	@for module in $(MODULES); do \
		printf '\n[fix] %s\n' "$$module"; \
		(cd "$$module" && go fix ./... && golangci-lint fmt && golangci-lint run --fix ./...) || exit $$?; \
	done

# List all discovered modules used by tests and releases.
modules:
	@printf '%s\n' $(MODULES)

# Prepare and publish the next patch release after confirmation.
release-patch:
	@./scripts/release.sh patch "$$RELEASE_SOURCE"

# Prepare a breaking release; v2+ requires an import-path migration.
release:
	@./scripts/release.sh break "$$RELEASE_SOURCE"

# Inspect the saved release and remote refs.
release-inspect:
	@./scripts/release.sh inspect

# Resume the saved release without changing its version or candidate.
release-resume:
	@./scripts/release.sh resume

# Archive a successfully published and verified release.
release-finish:
	@./scripts/release.sh finish

release-abandon:
	@./scripts/release.sh abandon

.PHONY: setup build vet fmt check run
ifneq ($(wildcard .tools/bin/golangci-lint),)
export PATH := $(CURDIR)/.tools/go/bin:$(CURDIR)/.tools/bin:$(PATH)
endif
ifneq ($(wildcard .tools/pdf/bin/python),)
export RAGY_PDF_PYTHON ?= $(CURDIR)/.tools/pdf/bin/python
endif

setup:
	@bash scripts/setup.sh

build vet fmt:
	@for module in $(MODULES); do \
		printf '\n[%s] %s\n' "$@" "$$module"; \
		(cd "$$module" && if [ "$@" = fmt ]; then golangci-lint fmt; else go $@ ./...; fi) || exit $$?; \
	done

# Keep the development gate independent of Docker and external services.
check:
	@$(MAKE) build
	@$(MAKE) vet
	@$(MAKE) lint
	@$(MAKE) test

run:
	@go run ./examples/local-bm25

.PHONY: local-ci compare
local-ci:
	@bash scripts/local-ci.sh

compare:
	@python3 scripts/compare.py
