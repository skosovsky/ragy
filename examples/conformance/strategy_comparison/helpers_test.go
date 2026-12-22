package main

import (
	"context"
	"errors"
	"testing"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

const question = "сколько стоит осмотр"

func document(id, text string) retrieval.Document[task19.Meta] {
	return retrieval.Document[task19.Meta]{
		ID: id, Content: text, Score: 1, ScoreSemantics: "fixture", ScoreState: retrieval.ScorePresent,
	}
}

func weakDocument(id string) retrieval.Document[task19.Meta] {
	return document(id, "осмотр зала")
}
func goodDocument(id string) retrieval.Document[task19.Meta] {
	return document(id, "осмотр стоит 100 рублей")
}

// publicScope is the one-field schema of the stubs with its mandatory filter.
func publicScope() (filter.Schema, filter.Condition) {
	builder := filter.NewSchema()
	field, errField := builder.String("scope")
	schema, errSchema := builder.Build()
	conditions, errBuilder := filter.NewBuilder(schema)
	if err := errors.Join(errField, errSchema, errBuilder); err != nil {
		panic(err)
	}
	mandatory, err := filter.In(conditions, field, "public").Build()
	if err != nil {
		panic(err)
	}
	return schema, mandatory
}

func stubSchema() filter.Schema {
	schema, _ := publicScope()
	return schema
}

// stub is one branch with an observable number of physical calls.
type stub struct {
	docs  []retrieval.Document[task19.Meta]
	err   error
	after func()
	calls int
	last  request
}

func (s *stub) Schema() filter.Schema { return stubSchema() }
func (s *stub) ReadCapabilities() access.Capabilities {
	return access.Capabilities{ScopeProfile: true, PinnedPublication: true}
}

func (s *stub) Retrieve(_ context.Context, q request) (retrieval.ResultSet[task19.Meta], error) {
	s.calls++
	s.last = q
	if s.after != nil {
		s.after()
	}
	return resultSet(s.docs...), s.err
}

func resultSet(docs ...retrieval.Document[task19.Meta]) retrieval.ResultSet[task19.Meta] {
	return retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[task19.Meta]{})
}

func newRequest(host intent) request {
	return request{
		Read: retrieval.UnrestrictedRead(), Text: question, Intent: host,
		Options: retrieval.RetrieveOptions{TopK: task19.CandidateLimit},
	}
}

func newSearch(t *testing.T, catalog, knowledge backend) *weakSearch {
	t.Helper()
	route, err := newCatalogRoute(catalog, knowledge, nil)
	if err != nil {
		t.Fatal(err)
	}
	search, err := newWeakSearch(route, knowledgeBranch, knowledge, predicate{Shared: 2})
	if err != nil {
		t.Fatal(err)
	}
	return search
}
