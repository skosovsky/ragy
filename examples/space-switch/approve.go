//go:build darwin || linux

package spaceswitch

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strings"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	questionResults = 3
	p95Share        = 0.95
)

// Approve collects every reason against the switch. Only an empty list gives an approval.
func (h *host) Approve(ctx context.Context, name string, proof receipt, about []question) (approval, error) {
	target, err := h.pair(name)
	if err != nil {
		return approval{}, err
	}
	current := h.Selected()
	active, err := h.pair(current.Active)
	if err != nil {
		return approval{}, err
	}
	if target == active || len(about) == 0 {
		return approval{}, ragy.ErrInvalidArgument
	}
	var reasons []string
	if proof.At == (mark{}) || !h.journal.contains(proof.At) {
		reasons = append(reasons, "copy: no restored copy of this journal")
	}
	head := h.journal.head()
	if target.applied() != head || active.applied() != head {
		return approval{}, &refusal{Reasons: append(reasons, "lag: a pair has not applied the journal")}
	}
	for _, p := range []*pair{active, target} {
		if err = p.verify(ctx); err != nil {
			if ctx.Err() != nil {
				return approval{}, ctx.Err()
			}
			return approval{}, &refusal{Reasons: append(reasons, "index: "+err.Error())}
		}
	}
	costs, err := h.costs(active, target)
	if err != nil {
		return approval{}, err
	}
	out := approval{target: name, profile: target.profile, decision: current.Decision}
	if out.Old, err = h.Measure(ctx, current.Active, about); err != nil {
		return approval{}, err
	}
	if out.New, err = h.Measure(ctx, name, about); err != nil {
		return approval{}, err
	}
	reasons = append(append(reasons, costs...), h.losses(out.Old, out.New)...)
	if len(reasons) > 0 {
		return approval{}, &refusal{Reasons: reasons}
	}
	return out, nil
}

func (h *host) costs(active, target *pair) ([]string, error) {
	before, err := active.size()
	if err != nil {
		return nil, err
	}
	after, err := target.size()
	if err != nil {
		return nil, err
	}
	var reasons []string
	if took := target.ran(); took == 0 || took > h.limits.MaxCatchUp {
		reasons = append(reasons, fmt.Sprintf("catch-up: %s", took))
	}
	if float64(after) > h.limits.MaxIndexGrowth*float64(before) {
		reasons = append(reasons, fmt.Sprintf("growth: %d bytes after %d", after, before))
	}
	spent := target.spent()
	if spent.UnknownTokenCalls > h.limits.MaxUnknownCalls || spent.InputTokens > h.limits.MaxInputTokens {
		reasons = append(reasons, fmt.Sprintf(
			"tokens: %d known, %d calls unknown", spent.InputTokens, spent.UnknownTokenCalls))
	}
	return reasons, nil
}

func (h *host) losses(before, after quality) []string {
	var reasons []string
	if h.limits.MinRecall <= 0 || after.recall() < h.limits.MinRecall || after.recall() < before.recall() {
		reasons = append(reasons, fmt.Sprintf("recall: %.4f after %.4f", after.recall(), before.recall()))
	}
	if after.Delivered < after.Found {
		reasons = append(reasons, "delivery: a found paragraph is not in the request")
	}
	if after.Quoted < after.Delivered {
		reasons = append(reasons, "quotes: a delivered quote is not confirmed")
	}
	if after.Denied > 0 {
		reasons = append(reasons, "rights: a document of another group was returned")
	}
	if after.P95 > h.limits.MaxP95 {
		reasons = append(reasons, fmt.Sprintf("p95: %s", after.P95))
	}
	return reasons
}

// Measure asks one pair the same questions through the ordinary read path.
func (h *host) Measure(ctx context.Context, name string, about []question) (quality, error) {
	out := quality{Questions: len(about)}
	var times []time.Duration
	for _, q := range about {
		took, err := h.ask(ctx, name, q, &out)
		if err != nil {
			return quality{}, err
		}
		times = append(times, took)
	}
	if len(times) > 0 {
		slices.Sort(times)
		rank := int(math.Ceil(float64(len(times)) * p95Share))
		out.P95 = times[rank-1]
	}
	return out, nil
}

func (h *host) ask(ctx context.Context, name string, q question, out *quality) (time.Duration, error) {
	reading, err := h.openOn(ctx, name, q.Group)
	if err != nil {
		return 0, err
	}
	defer reading.Close()
	started := time.Now()
	found, err := reading.Search(ctx, q.Text, questionResults)
	took := time.Since(started)
	if err != nil {
		return took, err
	}
	docs := found.Documents()
	for _, d := range docs {
		if d.Meta.Group != q.Group {
			out.Denied++
		}
	}
	part, ok := needed(docs, q)
	if !ok {
		return took, nil
	}
	out.Found++
	report, err := reading.Message(ctx, found, map[string][]retrieval.DeliveryPart{q.Key: {part}})
	if err != nil {
		return took, err
	}
	if report.Groups[q.Key].State != retrieval.DeliveryConfirmed {
		return took, nil
	}
	out.Delivered++
	quote, ok := quoteIn(report.Delivered, q.Quote)
	if !ok {
		return took, nil
	}
	checked, err := reading.Quotes(ctx, report.Delivered, []documents.Quote{quote})
	if err != nil {
		return took, err
	}
	if checked.Results[0].Verified {
		out.Quoted++
	}
	return took, nil
}

func needed(docs []retrieval.Document[groupMeta], q question) (retrieval.DeliveryPart, bool) {
	for i, d := range docs {
		location := d.SourceMapping.Fragments()[0].Location
		if location.Reference.Source == q.Key && strings.Contains(d.Content, q.Quote) {
			return retrieval.DeliveryPart{
				OriginalIndex: i, Span: source.ByteSpan{Start: 0, End: len(d.Content)}, Location: location,
			}, true
		}
	}
	return retrieval.DeliveryPart{}, false
}

func quoteIn(delivered retrieval.DeliveredText, text string) (documents.Quote, bool) {
	for _, e := range delivered.Elements {
		if start := strings.Index(delivered.Text[e.Span.Start:e.Span.End], text); start >= 0 {
			return documents.Quote{
				Fragment: e.SnippetIndex, Span: source.ByteSpan{Start: start, End: start + len(text)}, Text: text,
			}, true
		}
	}
	return documents.Quote{}, false
}
