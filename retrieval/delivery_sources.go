package retrieval

import (
	"cmp"
	"context"
	"slices"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/source"
)

// nil denotes current. A non-nil empty map is a pinned empty publication.
// Routing by target belongs to the backend. Locators carry source identity.
type deliverySources map[access.TargetRevision]bool

func deliveryInventory(p access.Publication) deliverySources {
	if p.IsCurrent() {
		return nil
	}
	set := make(deliverySources)
	for _, target := range p.Targets() {
		target.Target = ""
		set[target] = true
	}
	return set
}

func (set deliverySources) includes(locations []source.Locator) bool {
	if set == nil {
		return true
	}
	for _, loc := range locations {
		r := loc.Reference
		if !set[access.TargetRevision{Target: "", Namespace: r.Namespace, Source: r.Source, Revision: r.Revision, Transformation: r.Transformation, AccessFingerprint: r.AccessFingerprint}] {
			return false
		}
	}
	return len(locations) > 0
}

func checkInventory[K comparable, M any](
	set deliverySources,
	docs []Document[M],
	required map[K][]DeliveryPart,
	ranges deliveryIntervals,
) error {
	for _, doc := range docs {
		if err := ValidateDocument(doc); err != nil {
			return err
		}
		if !utf8.ValidString(doc.Content) {
			return ragy.ErrInvalidArgument
		}
		ranges.add(doc.SourceMapping)
		if set != nil && !set.includes(doc.SourceLocations()) {
			return access.Protect(ragy.ErrInvalidArgument)
		}
	}
	for _, parts := range required {
		for _, part := range parts {
			if !set.includes([]source.Locator{part.Location}) {
				return access.Protect(ragy.ErrInvalidArgument)
			}
		}
	}
	return ranges.validate()
}

// Equal source coordinates in the same retained representation must agree,
// including where two distinct chunks overlap only partially.
type deliveryInterval struct {
	span source.ByteSpan
	text string
}
type deliveryIntervals map[source.Reference][]deliveryInterval

func (all deliveryIntervals) add(m source.MappedText) {
	for _, f := range m.Fragments() {
		if f.Precision == source.ExactPrecision {
			r := f.Location.Reference
			all[r] = append(
				all[r],
				deliveryInterval{span: f.Location.Span, text: m.Text()[f.Rendered.Start:f.Rendered.End]},
			)
		}
	}
}

func (all deliveryIntervals) validate() error {
	for _, intervals := range all {
		slices.SortFunc(intervals, func(a, b deliveryInterval) int { return cmp.Compare(a.span.Start, b.span.Start) })
		// The comparison interval is the one reaching furthest to the right.
		right := intervals[0]
		for _, next := range intervals[1:] {
			if next.span.Start < right.span.End {
				start := next.span.Start - right.span.Start
				n := min(next.span.End, right.span.End) - next.span.Start
				if right.text[start:start+n] != next.text[:n] {
					return ragy.ErrInvalidArgument
				}
			}
			if next.span.End > right.span.End {
				right = next
			}
		}
	}
	return nil
}

func renderDelivery[M any](
	ctx context.Context,
	read access.Binding,
	docs []Document[M],
	o ArtifactRenderOptions[M],
	inventory deliverySources,
	ranges deliveryIntervals,
) (RetrievalContextArtifact[M], error) {
	// Observe every projection before the renderer can merge or drop it.
	mapping := o.Mapping
	if mapping != nil {
		o.Mapping = func(doc Document[M]) (source.MappedText, error) {
			m, err := mapping(doc)
			if err != nil {
				return source.MappedText{}, err
			}
			if err = m.Validate(); err != nil {
				return source.MappedText{}, err
			}
			if !inventory.includes(m.Supports()) {
				return source.MappedText{}, access.Protect(ragy.ErrInvalidArgument)
			}
			ranges.add(m)
			return m, nil
		}
	}
	a, err := (DefaultArtifactRenderer[M]{}).Render(ctx, read, NewResultSet(docs, nil), o)
	if err == nil && mapping != nil {
		err = ranges.validate()
	}
	return a, err
}
