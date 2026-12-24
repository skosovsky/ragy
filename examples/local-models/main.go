// Command local-models searches with two model servers of your own: one embeds the texts,
// the other reorders the candidates. Both addresses are given explicitly.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/adapters/openai/compatible"
	"github.com/skosovsky/ragy/adapters/tei/rerank"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

const (
	question       = "How do I get back into my account?"
	candidates     = 3
	best           = 2
	policyLifetime = time.Minute
	dimension      = 768
	supportTeam    = "support"
)

func main() {
	embeddings := flag.String("embeddings", "", "embedding server, for example http://localhost:8080/v1")
	reranker := flag.String("rerank", "", "reranker server, for example http://localhost:8081")
	flag.Parse()
	if err := run(context.Background(), *embeddings, *reranker, os.Stdout); err != nil {
		log.Fatal(err)
	}
}

var errRevoked = errors.New("policy revoked")

func run(ctx context.Context, embeddings, reranker string, out io.Writer) error {
	return runAs(ctx, embeddings, reranker, out, func(ctx context.Context, s access.Snapshot) error {
		if s.Identity != "support-reader" || s.PolicyEpoch != 1 {
			return errRevoked
		}
		return ctx.Err()
	})
}

func runAs(ctx context.Context, embeddings, reranker string, out io.Writer, authority access.AuthorityFunc) error {
	encoder, err := compatible.New(compatible.Config{
		BaseURL: embeddings,
		Space: embedding.Space{
			Model:         "BAAI/bge-base-en-v1.5",
			ModelRevision: "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a",
			Configuration: "bge-query-instruction",
			VectorSpace:   "notes",
			Dimension:     dimension,
			Metric:        embedding.Cosine,
		},
		QueryPrefix: "Represent this sentence for searching relevant passages: ",
	})
	if err != nil {
		return fmt.Errorf("-embeddings: %w", err)
	}
	ranker, err := rerank.New[noteMeta](rerank.Config{BaseURL: reranker, RawScores: true, TopN: best})
	if err != nil {
		return fmt.Errorf("-rerank: %w", err)
	}
	schema, read, err := supportReader(authority)
	if err != nil {
		return err
	}
	index, err := openNotes(ctx, schema, encoder, ranker, []note{
		{ID: "colors", Content: "Pick a color theme in the account settings.", Meta: noteMeta{Team: supportTeam}},
		{
			ID:      "reset",
			Content: "Reset a forgotten password with the link on the sign-in page.",
			Meta:    noteMeta{Team: supportTeam},
		},
		{
			ID:      "unlock",
			Content: "An account is unlocked thirty minutes after the last failed attempt.",
			Meta:    noteMeta{Team: supportTeam},
		},
		{ID: "salaries", Content: "The account of the salaries of the support team.", Meta: noteMeta{Team: "finance"}},
	})
	if err != nil {
		return err
	}
	found, err := index.search(ctx, read, question, candidates)
	if err != nil {
		return err
	}
	for _, item := range found.Documents() {
		// The host owns the time between this check and the output.
		if err = read.Check(ctx); err != nil {
			return err
		}
		if _, err = fmt.Fprintf(out, "%d %s %.2f\n", item.Rank, item.ID, item.Score); err != nil {
			return err
		}
	}
	return nil
}

// supportReader may read the notes of the support team only. A real host asks its own
// access policy here.
func supportReader(authority access.AuthorityFunc) (filter.Schema, access.Binding, error) {
	fields := filter.NewSchema()
	team, err := fields.String("team")
	if err != nil {
		return filter.Schema{}, access.Binding{}, err
	}
	schema, err := fields.Build()
	if err != nil {
		return filter.Schema{}, access.Binding{}, err
	}
	builder, err := filter.NewBuilder(schema)
	if err != nil {
		return filter.Schema{}, access.Binding{}, err
	}
	mandatory, err := filter.Eq(builder, team, supportTeam).Build()
	if err != nil {
		return filter.Schema{}, access.Binding{}, err
	}
	now := time.Now()
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity: "support-reader", PolicyEpoch: 1, IssuedAt: now, ExpiresAt: now.Add(policyLifetime),
		},
		Schema: schema, Mandatory: mandatory, Publication: access.CurrentPublication(), Now: time.Now,
		Authority: authority,
	})
	return schema, read, err
}

var _ retrieval.ReadCapabilityProvider = (*notes)(nil)
