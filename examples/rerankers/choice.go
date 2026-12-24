package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"

	"github.com/cohere-ai/cohere-go/v2/option"

	"github.com/skosovsky/ragy/access"
	cohere "github.com/skosovsky/ragy/adapters/cohere/rerank"
	jina "github.com/skosovsky/ragy/adapters/jina/rerank"
	tei "github.com/skosovsky/ragy/adapters/tei/rerank"
	"github.com/skosovsky/ragy/retrieval"
)

const (
	jinaV35    = "jina-reranker-v3.5"
	cohereFast = "rerank-v5.0-fast"
	coherePro  = "rerank-v5.0-pro"
	ownServer  = "tei"
)

var (
	errChoice = errors.New("name one reranker and the lowest score measured for it")
	errKey    = errors.New("the key of this service is not set")
)

// settings name one reranker. Nothing here is guessed or replaced.
type settings struct {
	reranker string
	address  string
	key      string
	minimum  float64
}

// choice is a reranker together with its threshold. The threshold belongs to this model:
// the same number means something else for another one.
type choice struct {
	ranker  retrieval.QueryReranker[noteMeta]
	minimum float64
}

func choose(s settings) (choice, error) {
	if math.IsNaN(s.minimum) {
		return choice{}, errChoice
	}
	ranker, err := open(s)
	if err != nil {
		return choice{}, fmt.Errorf("%q: %w", s.reranker, err)
	}
	return choice{ranker: ranker, minimum: s.minimum}, nil
}

func open(s settings) (retrieval.QueryReranker[noteMeta], error) {
	switch s.reranker {
	case jinaV35:
		return jina.New[noteMeta](jina.Config{APIKey: s.key, Model: s.reranker, BaseURL: s.address})
	case cohereFast, coherePro:
		if s.key == "" {
			return nil, errKey
		}
		options := []option.RequestOption{option.WithToken(s.key)}
		if s.address != "" {
			options = append(options, option.WithBaseURL(s.address))
		}
		sdk, err := cohere.NewSDK(&http.Client{CheckRedirect: noRedirect}, options...)
		if err != nil {
			return nil, err
		}
		return cohere.New[noteMeta](cohere.Config{SDK: sdk, Model: s.reranker})
	case ownServer:
		return tei.New[noteMeta](tei.Config{BaseURL: s.address, APIKey: s.key, RawScores: true})
	default:
		return nil, errChoice
	}
}

func noRedirect(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

// rank calls the chosen reranker once. After a failure it calls no other one: the scores of
// two models cannot stand in one list, and the texts would go to a service that nobody chose.
func (c choice) rank(
	ctx context.Context, read access.Binding, question string, found retrieval.ResultSet[noteMeta],
) (retrieval.ResultSet[noteMeta], error) {
	ranked, err := c.ranker.Rerank(ctx, read, question, found)
	if err != nil {
		return retrieval.NewResultSet[noteMeta](nil, nil), fmt.Errorf("rerank: %w", err)
	}
	var good []note
	for _, item := range ranked.Documents() {
		if item.Score >= c.minimum {
			good = append(good, item)
		}
	}
	return retrieval.DeliverRead(ctx, read, retrieval.NewResultSet(good, nil), nil, nil)
}
