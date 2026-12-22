package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

const weightedSemantics = retrieval.ScoreSemantics("host.named-rrf.relative-max:k=60")

// The range keeps every sum finite and every contribution above zero. It also
// rejects NaN and infinities.
const (
	minWeight = 1e-6
	maxWeight = 1e6
)

type branchWeight struct {
	Name   string  `json:"name"`
	Weight float64 `json:"weight"`
}

type namedSet struct {
	name string
	docs []retrieval.Document[task19.Meta]
}

// namedMerger binds weights to branch names at the composition point. Only rank
// contributes, so native scores on different scales are never added.
type namedMerger struct {
	k       int
	weights []branchWeight
}

func newNamedMerger(k int, weights ...branchWeight) (*namedMerger, error) {
	if k <= 0 || len(weights) == 0 {
		return nil, fmt.Errorf("%w: named fusion", ragy.ErrInvalidArgument)
	}
	seen := map[string]bool{}
	for _, w := range weights {
		if w.Name == "" || seen[w.Name] || !(w.Weight >= minWeight && w.Weight <= maxWeight) {
			return nil, fmt.Errorf("%w: branch weight %q", ragy.ErrInvalidArgument, w.Name)
		}
		seen[w.Name] = true
	}
	return &namedMerger{k: k, weights: slices.Clone(weights)}, nil
}

func (m *namedMerger) weight(name string) (float64, bool) {
	i := slices.IndexFunc(m.weights, func(w branchWeight) bool { return w.Name == name })
	if i < 0 {
		return 0, false
	}
	return m.weights[i].Weight, true
}

type fused struct {
	doc   retrieval.Document[task19.Meta]
	score float64
	last  string
}

// fusion collects one contribution per document from each named branch.
type fusion struct {
	byID  map[string]*fused
	order []*fused
}

func (f *fusion) add(doc retrieval.Document[task19.Meta], branch string, contribution float64) error {
	if err := retrieval.ValidateDocument(doc); err != nil {
		return err
	}
	current := f.byID[doc.ID]
	if current == nil {
		current = &fused{doc: doc, score: contribution, last: branch}
		current.doc.ScoreHistory = doc.ObservedScores()
		f.byID[doc.ID] = current
		f.order = append(f.order, current)
		return nil
	}
	if current.doc.Content != doc.Content || current.doc.Meta != doc.Meta {
		return fmt.Errorf("%w: conflicting payload for %q", ragy.ErrInvalidArgument, doc.ID)
	}
	if current.last == branch {
		return nil
	}
	current.last = branch
	current.score += contribution
	current.doc.ScoreHistory = append(current.doc.ScoreHistory, doc.ObservedScores()...)
	supports := slices.Clone(current.doc.SourceSupports)
	for _, location := range doc.SourceSupports {
		if !slices.Contains(supports, location) {
			supports = append(supports, location)
		}
	}
	current.doc.SourceSupports = supports
	return nil
}

// fuse rejects unknown and repeated names. An absent branch contributes nothing
// and does not change the weight of any other branch.
func (m *namedMerger) fuse(ctx context.Context, sets ...namedSet) (retrieval.ResultSet[task19.Meta], error) {
	names := map[string]bool{}
	out := fusion{byID: map[string]*fused{}}
	for _, set := range sets {
		weight, known := m.weight(set.name)
		if !known || names[set.name] {
			return nil, fmt.Errorf("%w: unknown or repeated branch %q", ragy.ErrInvalidArgument, set.name)
		}
		names[set.name] = true
		for rank, doc := range set.docs {
			if err := out.add(doc, set.name, weight/float64(m.k+rank+1)); err != nil {
				return nil, err
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return ranked(out.order), nil
}

func ranked(order []*fused) retrieval.ResultSet[task19.Meta] {
	slices.SortStableFunc(order, func(a, b *fused) int {
		switch {
		case a.score > b.score:
			return -1
		case a.score < b.score:
			return 1
		case a.doc.ID < b.doc.ID:
			return -1
		}
		return 1
	})
	docs := make([]retrieval.Document[task19.Meta], len(order))
	for i, item := range order {
		docs[i] = item.doc
		docs[i].Score = item.score / order[0].score
		docs[i].ScoreSemantics, docs[i].ScoreState = weightedSemantics, retrieval.ScoreNormalized
	}
	return retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[task19.Meta]{})
}

type recorderKey struct{}

// branchRecorder belongs to one request. AggregateNode drops empty branches and
// strips result wrappers before Merge, so position cannot identify a branch.
type branchRecorder struct {
	mu   sync.Mutex
	docs map[string][]string
}

func withBranches(ctx context.Context) context.Context {
	return context.WithValue(ctx, recorderKey{}, &branchRecorder{docs: map[string][]string{}})
}

// localIndex is a backend that declares its schema and access guarantees.
type localIndex interface {
	retrieval.Backend[struct{}, task19.Meta]
	retrieval.ReadCapabilityProvider
}

// boundBranch is a host backend whose name is fixed at composition.
type boundBranch struct {
	name string
	next localIndex
}

func (b boundBranch) Schema() filter.Schema { return b.next.Schema() }

func (b boundBranch) ReadCapabilities() access.Capabilities { return b.next.ReadCapabilities() }

func (b boundBranch) Retrieve(
	ctx context.Context,
	q retrieval.Query[struct{}],
) (retrieval.ResultSet[task19.Meta], error) {
	recorder, ok := ctx.Value(recorderKey{}).(*branchRecorder)
	if !ok {
		return nil, fmt.Errorf("%w: branch names are not bound to this request", ragy.ErrInvalidArgument)
	}
	result, err := b.next.Retrieve(ctx, q)
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	if _, repeated := recorder.docs[b.name]; repeated {
		return nil, errors.Join(err, fmt.Errorf("%w: repeated branch %q", ragy.ErrInvalidArgument, b.name))
	}
	recorder.docs[b.name] = documentIDs(result)
	return result, err
}

func documentIDs(set retrieval.ResultSet[task19.Meta]) []string {
	out := []string{}
	if set == nil {
		return out
	}
	for _, doc := range set.Documents() {
		out = append(out, doc.ID)
	}
	return out
}

// Merge recovers names from the request recorder. Aggregate order follows node
// order, which must equal the declared weight order; IDs verify the match.
func (m *namedMerger) Merge(
	ctx context.Context,
	sets ...retrieval.ResultSet[task19.Meta],
) (retrieval.ResultSet[task19.Meta], error) {
	recorder, ok := ctx.Value(recorderKey{}).(*branchRecorder)
	if !ok {
		return nil, fmt.Errorf("%w: branch names are not bound to this request", ragy.ErrInvalidArgument)
	}
	recorder.mu.Lock()
	defer recorder.mu.Unlock()
	for name := range recorder.docs {
		if _, known := m.weight(name); !known {
			return nil, fmt.Errorf("%w: unknown branch %q", ragy.ErrInvalidArgument, name)
		}
	}
	named := []namedSet{}
	for _, w := range m.weights {
		ids := recorder.docs[w.Name]
		if len(ids) == 0 {
			continue
		}
		if len(named) == len(sets) || !slices.Equal(ids, documentIDs(sets[len(named)])) {
			return nil, fmt.Errorf("%w: result does not belong to branch %q", ragy.ErrProtocol, w.Name)
		}
		named = append(named, namedSet{name: w.Name, docs: sets[len(named)].Documents()})
	}
	if len(named) != len(sets) {
		return nil, fmt.Errorf("%w: unbound result set", ragy.ErrProtocol)
	}
	return m.fuse(ctx, named...)
}
