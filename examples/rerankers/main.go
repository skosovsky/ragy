// Command rerankers searches one index and reorders the candidates with the reranker that
// you name. Another reranker needs no new index, only its own threshold.
package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lexical"
	"github.com/skosovsky/ragy/retrieval"
)

const (
	question       = "reset password"
	candidates     = 10
	policyLifetime = time.Minute
	supportTeam    = "support"
)

type noteMeta struct {
	Team string `json:"team"`
}

type note = retrieval.Document[noteMeta]

func main() {
	var s settings
	flag.StringVar(&s.reranker, "reranker", "", "jina-reranker-v3.5, rerank-v5.0-fast, rerank-v5.0-pro or tei")
	flag.StringVar(&s.address, "address", "", "address of the service, required for tei")
	flag.Float64Var(&s.minimum, "minimum", math.NaN(), "lowest score to show, measured for this reranker")
	flag.Parse()
	s.key = os.Getenv(map[string]string{
		jinaV35: "JINA_API_KEY", cohereFast: "COHERE_API_KEY", coherePro: "COHERE_API_KEY", ownServer: "TEI_API_KEY",
	}[s.reranker])
	if err := run(context.Background(), s, os.Stdout); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, s settings, out io.Writer) error {
	chosen, err := choose(s)
	if err != nil {
		return err
	}
	schema, read, err := supportReader(func(ctx context.Context, _ access.Snapshot) error { return ctx.Err() })
	if err != nil {
		return err
	}
	index, err := openNotes(schema)
	if err != nil {
		return err
	}
	found, err := find(ctx, index, read)
	if err != nil {
		return err
	}
	ranked, err := chosen.rank(ctx, read, question, found)
	if err != nil {
		return err
	}
	for _, item := range ranked.Documents() {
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

// openNotes builds the index from the texts alone. It knows nothing about rerankers.
func openNotes(schema filter.Schema) (*lexical.BM25Index[noteMeta], error) {
	index, err := lexical.NewBM25Index(
		schema, lexical.Config[noteMeta]{SearchFields: []string{"content"}}, lexical.DefaultTokenizer{}, nil,
	)
	if err != nil {
		return nil, err
	}
	support, finance := noteMeta{Team: supportTeam}, noteMeta{Team: "finance"}
	return index, index.Index([]note{
		{ID: "link", Content: "Reset a password with the link on the sign-in page.", Meta: support},
		{ID: "link-old", Content: "Reset a password with the link on the sign-in page.", Meta: support},
		{ID: "rules", Content: "A password has at least twelve characters.", Meta: support},
		{ID: "payroll", Content: "Reset the payroll password in the safe.", Meta: finance},
	})
}

// find returns only the notes that the reader may see, so only they can reach a reranker.
func find(
	ctx context.Context, index *lexical.BM25Index[noteMeta], read access.Binding,
) (retrieval.ResultSet[noteMeta], error) {
	return index.Retrieve(ctx, retrieval.Query[struct{}]{
		Text: question, Read: read, Options: retrieval.RetrieveOptions{TopK: candidates},
	})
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
