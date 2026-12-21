package main

import (
	"context"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/lexical/managed"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/retrieval"
)

// SendPinned uses the host's scoped tenant policy and published lexical target.
func SendPinned(
	ctx context.Context,
	store lifecycle.Store,
	namespace string,
	adapter *managed.Adapter[docMeta],
	policy access.ScopedConfig,
	send func(retrieval.Document[docMeta]) error,
) error {
	pub, err := lifecycle.CapturePublication(ctx, store, namespace, []string{"lexical"})
	if err != nil {
		return err
	}
	policy.Publication = pub
	read, err := access.Scoped(policy)
	if err != nil {
		return err
	}
	result, err := adapter.Retrieve(
		ctx,
		retrieval.Query[struct{}]{
			Read:    read,
			Text:    "reset password",
			Options: retrieval.RetrieveOptions{TopK: resultLimit},
		},
	)
	if err != nil {
		return err
	}
	for _, doc := range result.Documents() {
		if err = read.Check(ctx); err != nil {
			return err
		}
		if err = send(doc); err != nil {
			return err
		}
	}
	return nil
}
