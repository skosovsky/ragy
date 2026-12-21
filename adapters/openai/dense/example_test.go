package dense_test

import (
	"context"
	"errors"
	"fmt"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"

	ragy "github.com/skosovsky/ragy"
	client "github.com/skosovsky/ragy/adapters/openai/dense"
	root "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

func ExampleClient_Embed() {
	sdk := openai.NewClient(option.WithAPIKey("host-credential"), option.WithMaxRetries(0))
	encoder, err := client.New(client.Config{SDK: &sdk, Space: embedding.Space{
		Model:         "text-embedding-3-small",
		ModelRevision: "host-pinned",
		Configuration: "host-preprocessing-v1",
		VectorSpace:   "query-document-pair",
		Dimension:     2,
		Metric:        embedding.Dot,
	}, Limits: embedding.Limits{MaxInputs: 2}})
	if err != nil {
		panic(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel() // Demonstrates error/accounting handling without a provider dispatch.
	// This fixture supplies the count for the one literal below. In production,
	// inject the tokenizer for the selected model.
	count := func(_ context.Context, _ string) (int, error) { return 1, nil }
	req := root.Request{Inputs: []string{"question"}, Purpose: embedding.Query}
	out, err := embedWithinLimits(ctx, req, count, encoder.Embed)
	if err != nil {
		// Observed usage may be known after rejected materialization; never consume vectors on error.
		fmt.Println(errors.Is(err, context.Canceled), out.Usage.InputTokensKnown, len(out.Embeddings))
	}
	// Output: true false 0
}

func embedWithinLimits(
	ctx context.Context,
	request root.Request,
	count func(context.Context, string) (int, error),
	send func(context.Context, root.Request) (root.Result, error),
) (root.Result, error) {
	remaining := 300000
	for _, input := range request.Inputs {
		if err := ctx.Err(); err != nil {
			return root.Result{}, err
		}
		n, err := count(ctx, input)
		if err != nil {
			return root.Result{}, err
		}
		if n < 0 || n > 8192 || n > remaining {
			return root.Result{}, ragy.ErrInvalidArgument
		}
		remaining -= n
	}
	if err := ctx.Err(); err != nil {
		return root.Result{}, err
	}
	return send(ctx, request)
}
