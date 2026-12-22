//go:build darwin || linux

package main

import (
	"context"
	"errors"
	"time"

	"github.com/skosovsky/ragy/examples/conformance/internal/task19"

	"github.com/skosovsky/ragy/retrieval"
)

const (
	baselineProfile = "baseline"
	tensorProfile   = "tensor-candidate-maxsim"
)

func task19Command(corpusPath, splitPath, requiredPath, output string) error {
	if corpusPath == "" || splitPath == "" || requiredPath == "" || output == "" {
		return errors.New("task19 requires -task19-corpus, -task19-split, -task19-required and -task19-output")
	}
	in, err := task19.Load(corpusPath, splitPath, requiredPath)
	if err != nil {
		return err
	}
	if _, err = task19.CheckFreeze(in); err != nil {
		return err
	}
	cleanup, _, err := task19.PrepareDenseTensor(context.Background(), in.Corpus)
	if err != nil {
		return err
	}
	defer cleanup()
	return task19.Execute(task19.Options{
		CorpusPath: corpusPath, SplitPath: splitPath, RequiredPath: requiredPath, Output: output,
		Strategies: []string{baselineProfile, tensorProfile},
		Comparisons: []task19.Comparison{
			{Candidate: tensorProfile, Baseline: baselineProfile, Rule: task19.RankingRule},
		},
		Run: task19Run,
	})
}

func task19Run(ctx context.Context, c task19.Corpus, q task19.Query, strategy string, _ int) (task19.Row, error) {
	row := task19.Row{UsageKnown: true, BillingState: "no-provider-invoked"}
	if strategy == baselineProfile {
		started := time.Now()
		binding, index, err := task19.BM25(ctx, c, q)
		row.Prepared(started)
		if err != nil {
			return row, err
		}
		row.RetrievalCalls++
		result, err := index.Retrieve(
			ctx,
			retrieval.Query[struct{}]{
				Read:    binding,
				Text:    q.Text,
				Options: retrieval.RetrieveOptions{TopK: task19.CandidateLimit},
			},
		)
		docs := result.Documents()
		row.DispatchCandidates = append(row.DispatchCandidates, len(docs))
		if err != nil {
			return row, err
		}
		for _, doc := range docs {
			row.CandidateIDs = append(row.CandidateIDs, doc.ID)
		}
		err = task19.Pack(ctx, c, binding, docs[:min(task19.TopK, len(docs))], q.Required, &row)
		return row, err
	}
	// Both host hash encoding and native MaxSim run locally with no model dispatch.
	// Count the actual dense candidate and tensor query dispatches separately.

	binding, docs, err := task19.TensorRetrieveObserved(ctx, c, q, &row)
	if err != nil {
		return row, err
	}
	err = task19.Pack(ctx, c, binding, docs, q.Required, &row)
	return row, err
}
