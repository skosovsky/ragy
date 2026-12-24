package rerank_test

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"

	cohereclient "github.com/cohere-ai/cohere-go/v2/client"

	"github.com/skosovsky/ragy/adapters/cohere/rerank"
	"github.com/skosovsky/ragy/retrieval"
)

func ExampleClient_RerankWithUsage() {
	// Arrange a local service with an observable dispatch count.
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		_, _ = io.WriteString(
			w,
			`{"results":[{"index":0,"relevance_score":0.9}],"meta":{"billed_units":{"search_units":1}}}`,
		)
	}))
	defer server.Close()
	httpClient := &http.Client{
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	sdk, err := rerank.NewSDK(httpClient,
		cohereclient.WithToken("fixture"),
		cohereclient.WithBaseURL(server.URL),
	)
	if err != nil {
		panic(err)
	}
	ranker, err := rerank.New[struct{}](rerank.Config{SDK: sdk, Model: "rerank-v5.0-fast"})
	if err != nil {
		panic(err)
	}
	// Bound each document before invoking the service, which may truncate
	// long documents. A byte cap is a host policy, not a remote token guarantee.
	const maxDocumentBytes = 8
	submit := func(text string) error {
		if len(text) > maxDocumentBytes {
			return fmt.Errorf("document exceeds %d bytes", maxDocumentBytes)
		}
		docs := retrieval.NewResultSet(
			[]retrieval.Document[struct{}]{{ID: "a", Content: text}},
			retrieval.DocumentIDResolver[struct{}]{},
		)
		result, callErr := ranker.RerankWithUsage(context.Background(), retrieval.UnrestrictedRead(), "query", docs)
		if callErr != nil {
			return callErr
		}
		fmt.Println(result.Documents.Len(), result.Usage.BilledUnits, result.Usage.BilledUnitsKnown)
		return nil
	}
	err = submit("document")
	if err != nil {
		panic(err)
	}
	err = submit(strings.Repeat("x", maxDocumentBytes+1))
	fmt.Println(err, calls.Load())
	// Output:
	// 1 1 true
	// document exceeds 8 bytes 1
}
