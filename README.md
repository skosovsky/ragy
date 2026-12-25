# ragy

Ragy is a typed, capability-specific retrieval toolkit for host-defined business types. It provides filters, dense/lexical/tensor/graph retrieval, explicit composition and bounded source-aware recipes. Provider/storage adapters are separate modules. Hosts own IAM, original source retention, models/prompts, native drivers, billing, agent/tool loops and scheduling.

For contributors see the [documentation index](docs/README.md) and [development instructions](AGENTS.md). Run `make setup` once and `make check` before a commit.

## Install and run locally

The core module requires Go **1.27.5 or later** (`go.mod`). CI compiler and linter versions are pinned in `.github/workflows/ci.yml`; record the actual compiler/profile for your deployment. Rebuild existing binaries with the updated compiler. CI checks each module independently with GOWORK=off using lint, race, integration, e2e and vulnerability profiles. Reachable vulnerabilities and scanner errors block acceptance. Record import-only findings separately. See [verification](docs/verification.md) for the workspace cross-check. The core has no external runtime dependency. Choose a reviewed module version when reproducibility is required.

Upgrading from v0.11.1 breaks several contracts. Read the [v0.12.0 notice](docs/releases/v0.12.0/NOTICE.md) (in Russian) first.

```sh
mkdir ragy-demo
cd ragy-demo
go mod init example.com/ragy-demo
go get github.com/skosovsky/ragy
# Save the complete Go example below as main.go:
GOWORK=off go run .
```

From a repository checkout, run `GOWORK=off go run ./examples/local-bm25`. It prints `reset [acme]: Reset your password from account settings.` No external service or provider credential is needed.

The demo host binds a mandatory tenant predicate with `access.Scoped`. Use `retrieval.UnrestrictedRead()` only for an explicitly public local dataset. A query filter alone cannot enforce tenant policy.

For pinned reads, [the managed example](examples/local-bm25/pinned.go) captures the published lexical target with `lifecycle.CapturePublication`, binds it to the same tenant policy and calls `managed.Adapter.Retrieve`. Keep the binding through delivery. Check the error before using any data and call `read.Check(ctx)` again before sending. The host owns atomicity with external effects. This change needs no data migration.

```go
// Command local-bm25 demonstrates a complete local typed retrieval setup.
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lexical"
	"github.com/skosovsky/ragy/retrieval"
)

const resultLimit = 3
const policyLifetime = 10 * time.Second

type docMeta struct {
	Tenant string `json:"tenant"`
}

func main() {
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	schemaBuilder := filter.NewSchema()
	tenant, err := schemaBuilder.String("tenant")
	if err != nil {
		return fmt.Errorf("declare tenant: %w", err)
	}

	schema, err := schemaBuilder.Build()
	if err != nil {
		return fmt.Errorf("finalize schema: %w", err)
	}

	index, err := lexical.NewBM25Index[docMeta](schema, lexical.Config[docMeta]{
		SearchFields: []string{"content"},
	}, nil, nil)
	if err != nil {
		return fmt.Errorf("create BM25 index: %w", err)
	}

	if err = index.Index([]retrieval.Document[docMeta]{
		{ID: "reset", Content: "Reset your password from account settings.", Meta: docMeta{Tenant: "acme"}},
		{ID: "other", Content: "Reset your password using the admin portal.", Meta: docMeta{Tenant: "other"}},
	}); err != nil {
		return fmt.Errorf("index documents: %w", err)
	}

	builder, err := filter.NewBuilder(schema)
	if err != nil {
		return fmt.Errorf("create filter builder: %w", err)
	}

	condition, err := filter.Eq(builder, tenant, "acme").Build()
	if err != nil {
		return fmt.Errorf("build tenant filter: %w", err)
	}

	// The demo host has one active policy. Production hosts consult current IAM here.
	now := time.Now()
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity:    "acme-reader",
			PolicyEpoch: 1,
			IssuedAt:    now,
			ExpiresAt:   now.Add(policyLifetime),
		},
		Schema:      schema,
		Mandatory:   condition,
		Publication: access.CurrentPublication(),
		Now:         time.Now,
		Authority: access.AuthorityFunc(func(ctx context.Context, s access.Snapshot) error {
			if s.Identity != "acme-reader" || s.PolicyEpoch != 1 {
				return errors.New("policy revoked")
			}
			return ctx.Err()
		}),
	})
	if err != nil {
		return fmt.Errorf("bind read: %w", err)
	}

	pipeline, err := retrieval.NewExecutionPipelineBuilder[struct{}, docMeta, retrieval.NoExecutionMeta]().
		WithRoot(retrieval.BackendNode[struct{}, docMeta, retrieval.NoExecutionMeta]{Backend: index}).
		Build()
	if err != nil {
		return fmt.Errorf("build pipeline: %w", err)
	}

	result, retrieveErr := pipeline.Execute(ctx, retrieval.Query[struct{}]{
		Read: read,
		Text: "reset password",
		Options: retrieval.RetrieveOptions{
			TopK: resultLimit,
		},
	})

	return display(ctx, read, result, retrieveErr)
}

func display(
	ctx context.Context,
	read access.Binding,
	result retrieval.RetrievalResult[docMeta, retrieval.NoExecutionMeta],
	err error,
) error {
	// Protection wins even when joined with another error: never show payload.
	if access.IsProtectionFailure(err) {
		return errors.New("read protection failed; no documents displayed")
	}

	if err != nil {
		return errors.New("retrieval failed, no documents displayed")
	}
	if result.Coverage.IsPartial() {
		return errors.New("incomplete publication, no documents displayed")
	}

	for _, document := range result.Documents() {
		// The host owns atomicity between this check and external delivery.
		if checkErr := read.Check(ctx); checkErr != nil {
			return checkErr
		}
		if _, writeErr := fmt.Printf(
			"%s [%s]: %s\n",
			document.ID,
			document.Meta.Tenant,
			document.Content,
		); writeErr != nil {
			return writeErr
		}
	}
	return nil
}
```

Inspect protection first and use only the returned ResultSet for partial delivery. Read coverage and error both matter. Do not recover documents from an error-carried diagnostic set. See [errors and recovery](docs/errors-and-recovery.md).

## Public contracts

| Topic | Guide |
|---|---|
| Composition, planning, routing, scores/fusion, artifact handoff | [Integration](docs/integration.md) |
| Typed metadata, borrowed/owned captures, cooperative callbacks | [Ownership](docs/ownership.md) |
| Calls/tokens/rows/bytes/candidates, defaults and admission boundaries | [Limits](docs/limits.md) |
| Protection, partial delivery, unknown outcomes and replay | [Errors and recovery](docs/errors-and-recovery.md) |
| Lifecycle capture, generation/publication, pins and cleanup | [Lifecycle](lifecycle/README.md) |
| Retained source authority, layout and chunk projection | [Source](source/README.md), [layout](layout/README.md), [chunking](chunking/README.md) |
| First import from a folder or a site, recovery and missing documents | [First import example](examples/first-import/README.md) |
| Another embedding model, a new index, the switch and the rollback | [Space switch example](examples/space-switch/README.md) |
| Migration from gemini-embedding-001 to gemini-embedding-2 | [Gemini migration example](adapters/gemini/examples/migration/README.md) |
| Amounts from parsed tables and CSV | [Table cells example](examples/table-cells/README.md) |
| Graph extraction/resolution/materialization and summaries | [Graph ingestion](graphingest/README.md), [graph summary](recipe/graphsummary/README.md) |
| Local BM25, managed snapshots and persistent retrieval | [Lexical](lexical/README.md), [managed lexical](lexical/managed/README.md), [dense](dense/persistent/README.md), [tensor](tensor/README.md) |
| Embeddings of your own server in the OpenAI format | [Compatible servers](adapters/openai/compatible/README.md) |
| Reranking with your own Text Embeddings Inference server | [TEI](adapters/tei/README.md), [example with two servers](examples/local-models/README.md) |
| Reranking with Jina | [Jina](adapters/jina/README.md#reranking) |
| Another reranker without a new index | [Rerankers example](examples/rerankers/README.md) |
| Chunks encoded together with their document, Voyage | [Contextual embeddings](adapters/voyage/README.md), [example with two reports](adapters/voyage/examples/report/README.md) |
| Provider space identity, limits, transport and usage | [Embedding/providers](embedding/README.md) |
| Resource ledger and bounded recipes | [Budget](recipe/budget/README.md), [recipe](recipe/README.md) |
| Payload-free synchronous instrumentation | [Observation](observation/README.md) |
| Implemented contracts versus verified local/wire/live/quality profiles | [Capabilities](docs/capabilities.md) |
| Host/library responsibilities | [Architecture](docs/architecture.md) |
| Exact release source/modules/tags and recovery | [Release runbook](docs/release/runbook.md) |
| License, versioning, contribution and security inventory | [Project policies](docs/project-policies.md) |

Business metadata stays `TMeta`. Private adapter JSON maps and `filter.RawAttributes` are wire representations. A capability declaration must be supported by the adapter/host profile; it is not an authorization sandbox. Native scores need declared comparable scales; dense/lexical fusion belongs in composition, not inside storage adapters.

Historical acceptance percentages and scripted quality results do not establish production readiness. [Current verification scope](docs/capabilities.md) explains the evidence classes and conformance-helper limits. The root license and private security channel remain explicit owner decisions; no license is selected by this remediation.
