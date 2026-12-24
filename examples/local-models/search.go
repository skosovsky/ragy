package main

import (
	"cmp"
	"context"
	"fmt"
	"slices"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

type noteMeta struct {
	Team string `json:"team"`
}

type note = retrieval.Document[noteMeta]

// notes is a small index in memory. It finds candidates by their vectors, and the
// reranker then reads the question together with the text of every candidate.
type notes struct {
	schema  filter.Schema
	codec   retrieval.MetadataEncoder[noteMeta]
	encoder dense.Embedder
	ranker  retrieval.QueryReranker[noteMeta]
	items   []note
	vectors []dense.Embedding
}

func openNotes(
	ctx context.Context, schema filter.Schema, encoder dense.Embedder, ranker retrieval.QueryReranker[noteMeta],
	items []note,
) (*notes, error) {
	texts := make([]string, 0, len(items))
	for _, item := range items {
		texts = append(texts, item.Content)
	}
	encoded, err := encoder.Embed(ctx, dense.Request{Inputs: texts, Purpose: embedding.Document})
	if err != nil {
		return nil, fmt.Errorf("embed notes: %w", err)
	}
	return &notes{
		schema: schema, codec: retrieval.NewJSONCodec[noteMeta](schema), encoder: encoder, ranker: ranker,
		items: items, vectors: encoded.Embeddings,
	}, nil
}

func (n *notes) Schema() filter.Schema { return n.schema }

// ReadCapabilities tells that find applies the mandatory filter to every note.
func (n *notes) ReadCapabilities() access.Capabilities {
	return access.Capabilities{ScopeProfile: true, PinnedPublication: false, RequirePinnedPublication: false}
}

// search finds candidates that the reader may see and reorders them.
func (n *notes) search(
	ctx context.Context, read access.Binding, question string, candidates int,
) (retrieval.ResultSet[noteMeta], error) {
	found, err := n.find(ctx, read, question, candidates)
	// The same binding guards both calls. Without the right to read nothing is returned.
	found, err = retrieval.DeliverRead(ctx, read, found, err, retrieval.DocumentIDResolver[noteMeta]{})
	if err != nil {
		return found, err
	}
	return n.ranker.Rerank(ctx, read, question, found)
}

func (n *notes) find(
	ctx context.Context, read access.Binding, question string, candidates int,
) (retrieval.ResultSet[noteMeta], error) {
	request, err := retrieval.PrepareRead(ctx, retrieval.Query[struct{}]{Read: read, Text: question}, n)
	if err != nil {
		return nil, err
	}
	encoded, err := n.encoder.Embed(ctx, dense.Request{Inputs: []string{question}, Purpose: embedding.Query})
	if err != nil {
		return nil, fmt.Errorf("embed question: %w", err)
	}
	var out []note
	for i, item := range n.items {
		allowed, matchErr := retrieval.MatchDocument(n.codec, item, request.Options.Filters)
		if matchErr != nil {
			return nil, matchErr
		}
		if !allowed {
			continue
		}
		if item.Score, err = dense.Similarity(ctx, encoded.Embeddings[0], n.vectors[i]); err != nil {
			return nil, err
		}
		item.ScoreState, item.ScoreSemantics = retrieval.ScorePresent, "cosine"
		out = append(out, item)
	}
	slices.SortStableFunc(out, func(a, b note) int { return cmp.Compare(b.Score, a.Score) })
	return retrieval.NewResultSet(out[:min(candidates, len(out))], retrieval.DocumentIDResolver[noteMeta]{}), nil
}
