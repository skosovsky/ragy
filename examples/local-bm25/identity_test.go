package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lexical"
	r "github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

type ticketIdentity struct{}

func (ticketIdentity) Resolve(d r.Document[ticket]) r.Identity {
	return r.Identity{DocumentID: d.ID, MergeKey: "same-ticket"}
}

func ticketDocument(owner, id, text string) r.Document[ticket] {
	return r.Document[ticket]{
		ID:             id,
		Content:        text,
		Meta:           ticket{Tenant: owner, key: 42},
		SourceSupports: []source.Locator{{Reference: ref(owner), Kind: source.DocumentLocation}},
	}
}

func TestBM25(t *testing.T) {
	// Arrange.
	schema, read, _ := binding(t)
	idx, err := lexical.NewBM25Index(
		schema,
		lexical.Config[ticket]{SearchFields: []string{"content"}, Codec: new(ticketCodec), Resolver: ticketIdentity{}},
		nil,
		nil,
	)
	ok(t, err)
	p, err := r.NewExecutionPipelineBuilder[struct{}, ticket, r.NoExecutionMeta]().WithRoot(r.BackendNode[struct{}, ticket, r.NoExecutionMeta]{Backend: idx}).
		Build()
	ok(t, err)
	q := r.Query[struct{}]{Read: read, Text: "reset", Options: r.RetrieveOptions{TopK: 3}}
	ok(t, idx.Index([]r.Document[ticket]{ticketDocument("a", "a/1", "reset"), ticketDocument("b", "b/1", "reset")}))
	for _, pair := range [][2]string{{"a", "b"}, {"b", "a"}, {"a", "a"}} {
		// Act.
		collision := idx.Index(
			[]r.Document[ticket]{ticketDocument(pair[0], "1", "reset"), ticketDocument(pair[1], "1", "reset")},
		)
		direct, directErr := idx.Retrieve(t.Context(), q)
		via, pipelineErr := p.Execute(t.Context(), q)
		// Assert.
		if !errors.Is(collision, ragy.ErrInvalidArgument) {
			t.Fatal("expected duplicate ID rejection", pair)
		}
		ok(t, directErr)
		ok(t, pipelineErr)
		for _, docs := range [][]r.Document[ticket]{direct.Documents(), via.Documents()} {
			if len(docs) != 1 || docs[0].ID != "a/1" || docs[0].Meta.key != 42 || docs[0].Meta.Tenant != "a" ||
				len(docs[0].SourceLocations()) != 1 ||
				docs[0].SourceLocations()[0].Reference != ref("a") {
				t.Fatal("lost typed ticket or source")
			}
		}
	}
}

type checkedEncoder struct{ onSecond func() error }

func (e checkedEncoder) Encode(meta ticket) (filter.RawAttributes, error) {
	if meta.Tenant == "b" {
		if err := e.onSecond(); err != nil {
			return nil, err
		}
	}
	return filter.RawAttributes{"tenant": meta.Tenant}, nil
}

func TestBM25EncoderFailure(t *testing.T) {
	for _, mode := range []string{"encode", "cancel", "revoke"} {
		for _, path := range []string{"direct", "pipeline"} {
			t.Run(mode+"/"+path, func(t *testing.T) {
				checkEncoderFailure(t, mode, path)
			})
		}
	}
}

func checkEncoderFailure(t *testing.T, mode, path string) {
	t.Helper()
	// Arrange.
	schema, read, c := binding(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	cause := errors.New("encoder failed")
	encoder := checkedEncoder{onSecond: func() error {
		switch mode {
		case "cancel":
			cancel()
		case "revoke":
			c.expire, c.at, c.onCheck = c.checks+1, c.now, func() error { return cause }
		default:
			return cause
		}
		return nil
	}}
	idx, err := lexical.NewBM25Index(
		schema,
		lexical.Config[ticket]{SearchFields: []string{"content"}, Codec: encoder},
		nil,
		nil,
	)
	ok(t, err)
	ok(
		t,
		idx.Index(
			[]r.Document[ticket]{ticketDocument("a", "a/1", "reset"), ticketDocument("b", "b/1", "reset")},
		),
	)
	p, err := r.NewExecutionPipelineBuilder[struct{}, ticket, r.NoExecutionMeta]().WithRoot(r.BackendNode[struct{}, ticket, r.NoExecutionMeta]{Backend: idx}).
		Build()
	ok(t, err)
	q := r.Query[struct{}]{Read: read, Text: "reset", Options: r.RetrieveOptions{TopK: 3}}
	// Act.
	var docs []r.Document[ticket]
	if path == "pipeline" {
		result, failure := p.Execute(ctx, q)
		docs, err = result.Documents(), failure
	} else {
		result, failure := idx.Retrieve(ctx, q)
		docs, err = result.Documents(), failure
	}
	// Assert.
	if mode == "cancel" {
		cause = context.Canceled
	}
	if len(docs) != 0 || !errors.Is(err, cause) || !access.IsProtectionFailure(err) ||
		strings.Contains(err.Error(), "encoder failed") {
		t.Fatalf("documents=%d error=%v", len(docs), err)
	}
}

type ticketResults struct{ r.ResultSet[ticket] }
type resolvedTickets struct{ ticketResults }

func (s resolvedTickets) IdentityResolver() r.IdentityResolver[ticket] {
	return r.ResolverFor(s.ResultSet)
}

func TestBM25MergeIdentity(t *testing.T) {
	// Arrange.
	schema, read, _ := binding(t)
	idx, err := lexical.NewBM25Index(
		schema,
		lexical.Config[ticket]{SearchFields: []string{"content"}, Codec: new(ticketCodec), Resolver: ticketIdentity{}},
		nil,
		nil,
	)
	ok(t, err)
	ok(
		t,
		idx.Index(
			[]r.Document[ticket]{
				ticketDocument("a", "a/1", "common obsolete"),
				ticketDocument("a", "a/2", "common stable"),
			},
		),
	)
	find := func(text string) r.ResultSet[ticket] {
		t.Helper()
		rs, findErr := idx.Retrieve(
			t.Context(),
			r.Query[struct{}]{Read: read, Text: text, Options: r.RetrieveOptions{TopK: 3}},
		)
		ok(t, findErr)
		return rs
	}
	// Act.
	ok(t, idx.Upsert(ticketDocument("a", "a/1", "common current")))
	hits := find("common")
	// Assert.
	if hits.Len() != 2 || !find("obsolete").IsEmpty() || find("current").Documents()[0].ID != "a/1" ||
		find("stable").Documents()[0].ID != "a/2" {
		t.Fatal("upsert changed the wrong document")
	}
	for _, tc := range []struct {
		set  r.ResultSet[ticket]
		want int
	}{{resolvedTickets{ticketResults{hits}}, 1}, {ticketResults{hits}, 2}} {
		// Act.
		resolver := r.ResolverFor(tc.set)
		merged, mergeErr := r.NewScoreMerger(resolver).Merge(t.Context(), tc.set)
		unique, dedupErr := r.RewrapResultSet(tc.set, resolver).Dedup()
		// Assert.
		ok(t, mergeErr)
		ok(t, dedupErr)
		if merged.Len() != tc.want || unique.Len() != tc.want {
			t.Errorf("merged=%d unique=%d want=%d", merged.Len(), unique.Len(), tc.want)
		}
	}
}

type invalidTicketError struct{ payload ticket }

func (*invalidTicketError) Error() string { return "invalid ticket" }

func TestScopedEncoderOpaque(t *testing.T) {
	for _, path := range []string{"direct", "pipeline"} {
		t.Run(path, func(t *testing.T) {
			// Arrange
			schema, read, _ := binding(t)
			denied := ticketDocument("b", "b/1", "reset")
			cause := &invalidTicketError{payload: denied.Meta}
			encoder := checkedEncoder{onSecond: func() error { return cause }}
			idx, err := lexical.NewBM25Index(
				schema,
				lexical.Config[ticket]{SearchFields: []string{"content"}, Codec: encoder},
				nil,
				nil,
			)
			ok(t, err)
			ok(t, idx.Index([]r.Document[ticket]{ticketDocument("a", "a/1", "reset"), denied}))
			p, err := r.NewExecutionPipelineBuilder[struct{}, ticket, r.NoExecutionMeta]().WithRoot(r.BackendNode[struct{}, ticket, r.NoExecutionMeta]{Backend: idx}).
				Build()
			ok(t, err)
			q := r.Query[struct{}]{Read: read, Text: "reset", Options: r.RetrieveOptions{TopK: 3}}
			// Act
			if path == "direct" {
				_, err = idx.Retrieve(t.Context(), q)
			} else {
				_, err = p.Execute(t.Context(), q)
			}
			// Assert
			if !access.IsProtectionFailure(err) || !errors.Is(err, cause) {
				t.Fatalf("lost cause: %v", err)
			}
			if recovered, found := errors.AsType[*invalidTicketError](err); found {
				t.Fatalf("errors.As returned denied tenant=%s key=%d", recovered.payload.Tenant, recovered.payload.key)
			}
		})
	}
}

func TestBM25DuplicateBeforeEncoding(t *testing.T) {
	// Arrange.
	schema, _, _ := binding(t)
	calls := 0
	encoder := checkedEncoder{onSecond: func() error { calls++; return errors.New("unexpected encoding") }}
	idx, err := lexical.NewBM25Index(
		schema,
		lexical.Config[ticket]{SearchFields: []string{"content", "tenant"}, Codec: encoder},
		nil,
		nil,
	)
	ok(t, err)
	a, b := ticketDocument("a", "1", "reset"), ticketDocument("b", "1", "reset")
	for _, batch := range [][]r.Document[ticket]{{a, b}, {b, a}} {
		// Act.
		failure := idx.Index(batch)
		// Assert.
		if !errors.Is(failure, ragy.ErrInvalidArgument) || calls != 0 {
			t.Errorf("duplicate reached encoder: %v", failure)
		}
	}
}
