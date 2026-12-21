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
