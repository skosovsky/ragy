package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
	"github.com/skosovsky/ragy/retrieval"
)

const (
	baselineProfile        = "baseline"
	assessedProfile        = "bm25-assessed"
	catalogProfile         = "catalog-first"
	catalogAssessedProfile = "catalog-first-assessed"
	secondProfile          = "second-on-weak"
	alwaysBothProfile      = "always-both"
	rrfProfile             = "hybrid-rrf"
	namedProfile           = "hybrid-named"

	lexicalBranch = "lexical"
	denseBranch   = "dense"
	lexicalWeight = 1.0
	denseWeight   = 0.5
)

// parameters are chosen on calibration and frozen with this file.
type parameters struct {
	Rule        predicate `json:"predicate"`
	DenseWeight float64   `json:"dense_weight"`
}

func frozenParameters() parameters {
	return parameters{Rule: predicate{Shared: 2, Prefix: 0}, DenseWeight: denseWeight}
}

func strategies() []string {
	return []string{
		baselineProfile, assessedProfile, catalogProfile, catalogAssessedProfile,
		secondProfile, alwaysBothProfile, rrfProfile, namedProfile,
	}
}

func comparisons() []task19.Comparison {
	return []task19.Comparison{
		{Candidate: assessedProfile, Baseline: baselineProfile, Rule: task19.AbstentionRule},
		{Candidate: secondProfile, Baseline: catalogProfile, Rule: task19.RepeatSearchRule},
		{Candidate: secondProfile, Baseline: catalogAssessedProfile, Rule: task19.RepeatSearchRule},
		{Candidate: namedProfile, Baseline: rrfProfile, Rule: task19.RankingRule},
	}
}

// localCorpus removes web documents: no measured profile may reach that branch.
func localCorpus(c task19.Corpus) task19.Corpus {
	c.Documents = slices.DeleteFunc(slices.Clone(c.Documents), func(d task19.Document) bool {
		return d.Collection == webBranch
	})
	return c
}

type runner struct {
	local      task19.Corpus
	parameters parameters
}

func (r runner) run(ctx context.Context, _ task19.Corpus, q task19.Query, profile string, _ int) (task19.Row, error) {
	row := task19.Row{UsageKnown: true, BillingState: "no-provider-invoked; monetary-price-unavailable"}
	read, schema, err := task19.Binding(ctx, r.local, q.Scope, lexicalBranch)
	if err != nil {
		return row, err
	}
	dispatch := []int{}
	branch := func(name string, collections ...string) (observed, error) {
		defer row.Prepared(time.Now())
		docs := []retrieval.Document[task19.Meta]{}
		for _, doc := range task19.Documents(r.local) {
			if slices.Contains(collections, r.collection(doc.ID)) {
				docs = append(docs, doc)
			}
		}
		index, indexErr := task19.Index(ctx, read, schema, docs)
		return observed{name: name, next: index, calls: &row.Branches, dispatch: &dispatch}, indexErr
	}
	req := request{Read: read, Text: q.Text, Options: retrieval.RetrieveOptions{TopK: task19.CandidateLimit}}
	var result outcome
	switch profile {
	case baselineProfile, assessedProfile, rrfProfile, namedProfile:
		index, indexErr := branch(lexicalBranch, catalogBranch, knowledgeBranch)
		if indexErr != nil {
			return row, indexErr
		}
		result, err = r.single(ctx, q, req, index, profile, &row, &dispatch)
	case catalogProfile, catalogAssessedProfile, secondProfile, alwaysBothProfile:
		catalog, indexErr := branch(catalogBranch, catalogBranch)
		if indexErr != nil {
			return row, indexErr
		}
		knowledge, indexErr := branch(knowledgeBranch, knowledgeBranch)
		if indexErr != nil {
			return row, indexErr
		}
		result, err = r.routed(ctx, req, catalog, knowledge, profile)
		record(&row, dispatch)
	default:
		return row, fmt.Errorf("unknown profile %q", profile)
	}
	if err != nil {
		return row, err
	}
	err = r.deliver(ctx, q, read, profile, result, &row)
	return row, err
}

func (r runner) collection(id string) string {
	for _, doc := range r.local.Documents {
		if doc.ID == id {
			// Datasets without collections form one searchable branch.
			if doc.Collection == "" {
				return knowledgeBranch
			}
			return doc.Collection
		}
	}
	return ""
}

func record(row *task19.Row, dispatch []int) {
	row.RetrievalCalls += uint64(len(dispatch))
	row.DispatchCandidates = append(row.DispatchCandidates, dispatch...)
}

// single reads one lexical index and, for fusion profiles, one dense index.
func (r runner) single(
	ctx context.Context,
	q task19.Query,
	req request,
	index observed,
	profile string,
	row *task19.Row,
	dispatch *[]int,
) (outcome, error) {
	first, err := index.Retrieve(ctx, req)
	record(row, *dispatch)
	if err != nil {
		return outcome{}, err
	}
	docs := first.Documents()
	if profile == rrfProfile || profile == namedProfile {
		row.Branches = append(row.Branches, denseBranch)
		_, dense, denseErr := task19.DenseRetrieveObserved(ctx, r.local, q, row)
		if denseErr != nil {
			return outcome{}, denseErr
		}
		fused, fuseErr := r.fuse(ctx, profile, docs, dense)
		if fuseErr != nil {
			return outcome{}, fuseErr
		}
		docs = fused.Documents()
	}
	return outcome{docs: docs, state: r.parameters.Rule.assess(q.Text, docs)}, nil
}

func (r runner) fuse(
	ctx context.Context,
	profile string,
	lexical, dense []retrieval.Document[task19.Meta],
) (retrieval.ResultSet[task19.Meta], error) {
	resolver := retrieval.DocumentIDResolver[task19.Meta]{}
	if profile == rrfProfile {
		merger, err := retrieval.NewReciprocalRankFusion[task19.Meta](task19.RRFK, resolver)
		if err != nil {
			return nil, err
		}
		return merger.Merge(ctx, retrieval.NewResultSet(lexical, resolver), retrieval.NewResultSet(dense, resolver))
	}
	merger, err := newNamedMerger(
		task19.RRFK,
		branchWeight{Name: lexicalBranch, Weight: lexicalWeight},
		branchWeight{Name: denseBranch, Weight: r.parameters.DenseWeight},
	)
	if err != nil {
		return nil, err
	}
	return merger.fuse(ctx, namedSet{name: lexicalBranch, docs: lexical}, namedSet{name: denseBranch, docs: dense})
}

func (r runner) routed(ctx context.Context, req request, catalog, knowledge observed, profile string) (outcome, error) {
	if profile == alwaysBothProfile {
		first, err := catalog.Retrieve(ctx, req)
		if err != nil {
			return outcome{}, err
		}
		second, err := knowledge.Retrieve(ctx, req)
		if err != nil {
			return outcome{}, err
		}
		merged, err := r.fuse(ctx, rrfProfile, first.Documents(), second.Documents())
		if err != nil {
			return outcome{}, err
		}
		docs := merged.Documents()
		return outcome{docs: docs, state: r.parameters.Rule.assess(req.Text, docs)}, nil
	}
	route, err := newCatalogRoute(catalog, knowledge, nil)
	if err != nil {
		return outcome{}, err
	}
	if profile == secondProfile {
		search, searchErr := newWeakSearch(route, knowledgeBranch, knowledge, r.parameters.Rule)
		if searchErr != nil {
			return outcome{}, searchErr
		}
		return search.search(ctx, req)
	}
	result, err := route.Execute(ctx, req)
	if err != nil {
		return outcome{}, err
	}
	docs := result.Documents()
	return outcome{docs: docs, state: r.parameters.Rule.assess(req.Text, docs)}, nil
}

// deliver sends nothing for an insufficient assessed result, but keeps its IDs.
func (r runner) deliver(
	ctx context.Context,
	q task19.Query,
	read access.Binding,
	profile string,
	result outcome,
	row *task19.Row,
) error {
	row.StopReason = result.stopped
	row.CandidateIDs = nil
	for _, doc := range result.docs {
		row.CandidateIDs = append(row.CandidateIDs, doc.ID)
	}
	top := result.docs[:min(task19.TopK, len(result.docs))]
	assessed := slices.Contains(
		[]string{assessedProfile, catalogAssessedProfile, secondProfile, alwaysBothProfile},
		profile,
	)
	if assessed {
		sufficient := result.state == task19.StateSufficient
		row.Sufficiency = &sufficient
		if !sufficient {
			for _, doc := range top {
				row.Retrieved = append(row.Retrieved, doc.ID)
			}
			return errors.Join(ctx.Err(), read.Check(ctx))
		}
	}
	return task19.Pack(ctx, r.local, read, top, q.Required, row)
}
