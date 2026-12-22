package retrieval

import (
	"context"
	"crypto/rand"
	"slices"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/internal/nilvalue"
	"github.com/skosovsky/ragy/source"
)

// DeliveryPart binds an original (pre-selection) document interval to its
// authorized text location. Span is relative to Document.Content.
type DeliveryPart struct {
	OriginalIndex int
	Span          source.ByteSpan
	Location      source.Locator
}

// DeliveryState concerns evidence in a serialized message, not relevance or receipt.
type DeliveryState string

const (
	DeliveryConfirmed DeliveryState = "confirmed"
	DeliveryUnknown   DeliveryState = "unknown"
	DeliveryMissing   DeliveryState = "missing"
)

// DeliveryGroup preserves required part order. Missing takes precedence over unknown.
type DeliveryGroup struct {
	State DeliveryState
	Parts []DeliveryState
}

// DeliveryReport carries the exact serialized UTF-8 body measured by the host.
// Recheck the same binding immediately before transmitting Body unchanged.
// Delivered is the decoded projection of Body used for later quote checks.
type DeliveryReport[K comparable] struct {
	Body      string
	Used      int64
	Groups    map[K]DeliveryGroup
	Delivered DeliveredText
}

// DeliveredText is the decoded projection of one checked request. It lists only
// elements whose decoded bytes equal their snippet content; an uncertain
// projection lists none. Labels, separators and escaped wire offsets are not
// part of any element. The report and this projection are host-private.
type DeliveredText struct {
	Text     string
	Elements []DeliveredElement
}

// DeliveredElement addresses one serialized snippet ordinal in Text. Mapping
// describes exactly Text[Span]; a zero Mapping means precision was not observed.
type DeliveredElement struct {
	SnippetIndex int
	Span         source.ByteSpan
	Mapping      source.MappedText
}

// DeliveryElement links a serialized snippet ordinal to its decoded UTF-8 interval.
type DeliveryElement struct {
	SnippetIndex int
	Span         source.ByteSpan
}

// DeliveryProjection describes only the decoded message. Omitted elements mean
// deletion. A lossy transformation must set Uncertain and discard all elements.
type DeliveryProjection struct {
	RenderID  string
	Text      string
	Elements  []DeliveryElement
	Uncertain bool
}

// DeliveryOptions describes one immutable host decision. Select returns original
// positions in renderer order (nil callback selects all). Serialize owns the final
// envelope, including untrusted-data labels, and encodes the fresh render ID and
// snippet ordinals. Decode must derive the projection from its argument alone.
// All callbacks are trusted, read-only and must observe cancellation.
type DeliveryOptions[K comparable, M any] struct {
	Required  map[K][]DeliveryPart
	Select    func(context.Context, []Document[M]) ([]int, error)
	Render    ArtifactRenderOptions[M]
	Serialize func(ctx context.Context, renderID string, snippets []string) (string, error)
	Decode    func(context.Context, string) (DeliveryProjection, error)
}

// CheckDelivery snapshots requirements before selection, renders once and measures
// the final body separately with the same counter. The host supplies the authorized
// revision and authenticates its contents. This function never searches or sends.
func CheckDelivery[K comparable, M any](
	ctx context.Context,
	read access.Binding,
	rs ResultSet[M],
	o DeliveryOptions[K, M],
) (DeliveryReport[K], error) {
	if err := read.Check(ctx); err != nil {
		return DeliveryReport[K]{}, protectArtifactFailure(err)
	}
	report, err := checkDelivery(ctx, read, rs, o)
	if gate := read.Check(ctx); gate != nil {
		return DeliveryReport[K]{}, protectArtifactFailure(joinArtifactGate(gate, err))
	}
	if err != nil {
		return DeliveryReport[K]{}, protectArtifactFailure(err)
	}
	return report, nil
}

func checkDelivery[K comparable, M any](
	ctx context.Context,
	read access.Binding,
	rs ResultSet[M],
	o DeliveryOptions[K, M],
) (DeliveryReport[K], error) {
	var zero DeliveryReport[K]
	if nilvalue.IsNil(rs) || len(o.Required) == 0 || o.Serialize == nil || o.Decode == nil ||
		o.Render.CloneMeta == nil {
		return zero, ragy.ErrInvalidArgument
	}
	if err := validateArtifactOptions(o.Render); err != nil {
		return zero, err
	}
	n := rs.Len()
	if n < 0 || n > o.Render.Resource.MaxCandidates {
		return zero, ErrArtifactLimit
	}
	if err := read.Check(ctx); err != nil {
		return zero, err
	}
	docs := copyDocuments(rs.Documents())
	if len(docs) != n {
		return zero, ragy.ErrProtocol
	}
	inventory := deliveryInventory(read.Publication())
	sourcetext := make(deliveryIntervals)
	if err := checkInventory(inventory, docs, o.Required, sourcetext); err != nil {
		return zero, err
	}
	required, err := captureParts(docs, o.Required)
	if err != nil {
		return zero, err
	}
	if err = read.Check(ctx); err != nil {
		return zero, err
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	if o.Select != nil {
		order, err = o.Select(ctx, copyDocuments(docs))
		if err != nil {
			return zero, err
		}
		order = slices.Clone(order)
	}
	selected, err := selectDelivery(docs, order)
	if err != nil {
		return zero, err
	}
	a, err := renderDelivery(ctx, read, selected, o.Render, inventory, sourcetext)
	if err != nil {
		return zero, err
	}
	body, used, p, err := projectDelivery(ctx, read, a, o, inventory)
	if err != nil {
		return zero, err
	}
	states, err := deliveryStates(a, order, docs, p)
	if err != nil {
		return zero, err
	}
	return DeliveryReport[K]{
		Body: body, Used: used, Groups: groupDelivery(required, states), Delivered: deliveredText(a, p),
	}, nil
}

// deliveredText keeps elements already matched by projectedElements against
// their snippet content. deliveryStates has validated every snippet mapping.
func deliveredText[M any](a RetrievalContextArtifact[M], p DeliveryProjection) DeliveredText {
	out := DeliveredText{Text: p.Text, Elements: nil}
	if p.Uncertain {
		return out
	}
	for _, el := range p.Elements {
		out.Elements = append(out.Elements, DeliveredElement{
			SnippetIndex: el.SnippetIndex,
			Span:         el.Span,
			Mapping:      a.Snippets[el.SnippetIndex].Mapping,
		})
	}
	return out
}

func selectDelivery[M any](docs []Document[M], order []int) ([]Document[M], error) {
	if len(order) > len(docs) {
		return nil, ragy.ErrInvalidArgument
	}
	seen := make([]bool, len(docs))
	out := make([]Document[M], len(order))
	for i, index := range order {
		if index < 0 || index >= len(docs) || seen[index] {
			return nil, ragy.ErrInvalidArgument
		}
		seen[index] = true
		out[i] = docs[index]
	}
	return out, nil
}

type requiredPart struct {
	index int
	exact bool
}

func captureParts[K comparable, M any](
	docs []Document[M],
	required map[K][]DeliveryPart,
) (map[K][]requiredPart, error) {
	out := make(map[K][]requiredPart, len(required))
	for key, parts := range required {
		// NaN and composite keys containing it cannot address a result.
		if _, ok := required[key]; !ok || len(parts) == 0 {
			return nil, ragy.ErrInvalidArgument
		}
		for _, part := range parts {
			i := part.OriginalIndex
			if i < 0 || i >= len(docs) {
				return nil, ragy.ErrInvalidArgument
			}
			exact, err := exactDeliveryPart(docs[i], part)
			if err != nil {
				return nil, err
			}
			out[key] = append(out[key], requiredPart{index: i, exact: exact})
		}
	}
	return out, nil
}

func exactDeliveryPart[M any](doc Document[M], part DeliveryPart) (bool, error) {
	location := part.Location
	if part.Span.ValidateText(doc.Content) != nil || location.Validate() != nil ||
		location.Kind != source.TextLocation || location.Span.End-location.Span.Start != part.Span.End-part.Span.Start {
		return false, ragy.ErrInvalidArgument
	}
	if doc.SourceMapping.Text() == "" {
		return false, nil
	}
	m, err := doc.SourceMapping.Slice(part.Span)
	if err != nil {
		return false, err
	}
	exact := true
	for _, f := range m.Fragments() {
		if f.Precision != source.ExactPrecision || f.Origin != source.OriginalContent {
			exact = false
			continue
		}
		// A support-only prefix must not hide a contradictory exact suffix.
		if f.Location.Reference != location.Reference || f.Location.Span.Start != location.Span.Start+f.Rendered.Start {
			return false, ragy.ErrInvalidArgument
		}
	}
	return exact, nil
}

func projectDelivery[K comparable, M any](
	ctx context.Context,
	read access.Binding,
	a RetrievalContextArtifact[M],
	o DeliveryOptions[K, M], inventory deliverySources,
) (string, int64, DeliveryProjection, error) {
	var zero DeliveryProjection
	texts := make([]string, len(a.Snippets))
	for i, s := range a.Snippets {
		if !inventory.includes(s.Supports) {
			return "", 0, zero, access.Protect(ragy.ErrInvalidArgument)
		}
		texts[i] = s.Content
	}
	id := rand.Text()
	body, err := o.Serialize(ctx, id, texts)
	if err != nil {
		return "", 0, zero, err
	}
	used, err := measureArtifact(ctx, read, body, o.Render.Resource)
	if err != nil {
		return "", 0, zero, err
	}
	if used > o.Render.Resource.Limit {
		return "", 0, zero, ErrArtifactLimit
	}
	p, err := o.Decode(ctx, body)
	if err != nil {
		return "", 0, zero, err
	}
	if p.RenderID != id || !utf8.ValidString(p.Text) || (p.Uncertain && len(p.Elements) != 0) {
		return "", 0, zero, ragy.ErrProtocol
	}
	return body, used, p, nil
}

func deliveryStates[M any](
	a RetrievalContextArtifact[M],
	order []int,
	docs []Document[M],
	p DeliveryProjection,
) ([]DeliveryState, error) {
	present, err := projectedElements(a.Snippets, p)
	if err != nil {
		return nil, err
	}
	states := make([]DeliveryState, len(docs))
	for i, s := range a.Snippets {
		if !validRenderedSnippet(s, a.RenderedText) {
			return nil, ragy.ErrProtocol
		}
		if !present[i] && !p.Uncertain {
			continue
		}
		// The snippet mapping and flags describe the first input. Other inputs
		// retain their own mapping and flags even when the strings coincide.
		for j, c := range s.Contributors {
			original := order[c.InputIndex]

			states[original] = DeliveryUnknown
			if p.Uncertain || !c.FullDocument || c.DeliveryUncertain ||
				(j == 0 && (!s.FullDocument || s.DeliveryUncertain)) {
				continue
			}
			if s.Content != docs[original].Content {
				return nil, ragy.ErrProtocol
			}
			states[original] = DeliveryConfirmed
		}
	}
	return states, nil
}

func groupDelivery[K comparable](required map[K][]requiredPart, states []DeliveryState) map[K]DeliveryGroup {
	out := make(map[K]DeliveryGroup, len(required))
	for key, parts := range required {
		g := DeliveryGroup{State: DeliveryConfirmed, Parts: make([]DeliveryState, len(parts))}
		for i, part := range parts {
			state := states[part.index]
			if state == "" {
				state = DeliveryMissing
			}
			if state == DeliveryConfirmed && !part.exact {
				state = DeliveryUnknown
			}
			g.Parts[i] = state
			if state == DeliveryMissing || g.State == DeliveryConfirmed {
				g.State = state
			}
		}
		out[key] = g
	}
	return out
}

func projectedElements[M any](snippets []ContextSnippet[M], p DeliveryProjection) ([]bool, error) {
	present := make([]bool, len(snippets))
	last, end := -1, 0
	for _, el := range p.Elements {
		i, span := el.SnippetIndex, el.Span
		if i <= last || i >= len(present) || span.Start < end || !span.Matches(p.Text, snippets[i].Content) {
			return nil, ragy.ErrProtocol
		}
		present[i] = true
		last, end = i, span.End
	}
	return present, nil
}

func validRenderedSnippet[M any](s ContextSnippet[M], text string) bool {
	return s.RenderedSpan.Matches(text, s.Content) &&
		(s.Mapping.Text() == "" || (s.Mapping.Text() == s.Content && s.Mapping.Validate() == nil))
}
