package bridge

import (
	"bytes"
	"cmp"
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"

	"io"
	"maps"
	"math"
	"math/big"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/santhosh-tekuri/jsonschema/v6"

	"github.com/skosovsky/contexty"
	"github.com/skosovsky/memy"

	ragycontext "github.com/skosovsky/ragy/integration/contexty"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// SidecarSchema identifies the only accepted evidence wire contract.
//
//go:embed sidecar.schema.json
var wireSchema []byte

const SidecarSchema = "host.retrieval-context/1"
const maxJSONDepth = 64
const preservedPrecision = "preserved"
const unavailablePrecision = "unavailable"
const maxWireBytes = 16 * 1024 * 1024
const maxNumberBytes = 1024
const searchBackend = "retrieval"
const unavailableStatus = "unavailable"

// SourceIdentity is canonical source provenance, independent of canonical record revision.
type SourceIdentity struct {
	ID       string `json:"id"`
	Revision string `json:"revision"`
}

// Input retains original index score evidence and explicit canonical mapping.
type Input[U any] struct {
	Extractor      string                       `json:"extractor"`
	Losses         []string                     `json:"losses"`
	Uncertainties  []string                     `json:"uncertainties"`
	Sources        []SourceIdentity             `json:"sources"`
	Reference      Reference                    `json:"reference"`
	ArtifactID     string                       `json:"artifact_id"`
	Rank           int                          `json:"rank"`
	Score          float64                      `json:"score"`
	ScoreState     retrieval.ScoreState         `json:"score_state"`
	ScoreSemantics retrieval.ScoreSemantics     `json:"score_semantics"`
	ScoreHistory   []retrieval.ScoreObservation `json:"score_history"`
	Uncertainty    *U                           `json:"uncertainty"`
}

// Snippet excludes private metadata but keeps every renderer evidence association.
type Snippet struct {
	DocumentID        string                           `json:"document_id"`
	Content           string                           `json:"content"`
	Span              *source.ByteSpan                 `json:"span"`
	Mapping           source.MappedText                `json:"mapping"`
	Supports          []source.Locator                 `json:"supports"`
	Contributors      []retrieval.ArtifactContribution `json:"contributors"`
	FullDocument      bool                             `json:"full_document"`
	DeliveryUncertain bool                             `json:"delivery_uncertain"`
	Provenance        retrieval.Provenance             `json:"provenance"`
	Score             float64                          `json:"score"`
	ScoreState        retrieval.ScoreState             `json:"score_state"`
	ScoreSemantics    retrieval.ScoreSemantics         `json:"score_semantics"`
	ScoreHistory      []retrieval.ScoreObservation     `json:"score_history"`
	Rank              int                              `json:"rank"`
}

// Sidecar binds private evidence to one final decoded text, not JSON packing coordinates.
type Sidecar[U any] struct {
	Digest               string                          `json:"digest"`
	ProjectionCount      int                             `json:"projection_count"`
	RenderedSnippetCount int                             `json:"rendered_snippet_count"`
	UncertaintyType      string                          `json:"uncertainty_type"`
	Schema               string                          `json:"schema"`
	Scope                memy.Scope                      `json:"scope"`
	Epoch                memy.Version                    `json:"epoch"`
	Text                 string                          `json:"text"`
	RankPolicy           string                          `json:"rank_policy"`
	References           []Reference                     `json:"references"`
	Inputs               []Input[U]                      `json:"inputs"`
	Snippets             []Snippet                       `json:"snippets"`
	Coverage             []memy.Coverage                 `json:"coverage"`
	Progress             memy.RecallProgress             `json:"progress"`
	Partial              bool                            `json:"partial"`
	Omissions            int                             `json:"omissions"`
	Truncated            bool                            `json:"truncated"`
	Precision            string                          `json:"precision"`
	Resource             retrieval.ArtifactResourceUsage `json:"resource"`
	Diagnostics          []retrieval.PlannerDiagnostic   `json:"diagnostics"`
	Boundary             string                          `json:"boundary"`
}

func newSidecar[M, U, P, R any](
	a retrieval.RetrievalContextArtifact[M], projection ragycontext.Projection,
	refs []Reference,
	uncertainties []*U,
	scope memy.Scope,
	epoch memy.Version,
	batch Batch[M],
	progress memy.RecallProgress,
	items []mapped[M],
	records []memy.Ranked[P, R],
) Sidecar[U] {
	side := Sidecar[U]{
		ProjectionCount: len(refs), RenderedSnippetCount: len(a.Snippets),
		Schema: SidecarSchema,
		Scope:  scope,
		Epoch:  epoch,
		Text:   projection.Text, Truncated: projection.Truncated,
		RankPolicy:  RankPolicy,
		References:  refs,
		Coverage:    slices.Clone(batch.Coverage),
		Progress:    progress,
		Partial:     batch.Partial,
		Omissions:   batch.Omissions,
		Precision:   preservedPrecision,
		Resource:    a.Resource,
		Diagnostics: a.Diagnostics,
		Boundary:    a.UntrustedDataBoundary,
	}
	for i, ref := range refs {
		for _, item := range items {
			if item.ref == ref {
				d := item.doc
				side.Inputs = append(
					side.Inputs,
					Input[U]{
						Extractor:      records[i].Record.Provenance.Extractor,
						Losses:         slices.Clone(records[i].Record.Provenance.Losses),
						Uncertainties:  slices.Clone(records[i].Record.Provenance.Uncertainties),
						Sources:        canonicalSources(records[i].Record),
						Reference:      ref,
						ArtifactID:     d.ID,
						Rank:           d.Rank,
						Score:          d.Score,
						ScoreState:     d.ScoreState,
						ScoreSemantics: d.ScoreSemantics,
						ScoreHistory:   d.ScoreHistory,
						Uncertainty:    uncertainties[i],
					},
				)
				break
			}
		}
	}
	if projection.Uncertain {
		side.Precision = unavailablePrecision
	}
	for i, s := range a.Snippets {
		var span *source.ByteSpan
		if projection.Uncertain {
			s.DeliveryUncertain = true
			s.FullDocument = false
			s.Contributors = slices.Clone(s.Contributors)
			for j := range s.Contributors {
				s.Contributors[j].FullDocument = false
				s.Contributors[j].DeliveryUncertain = true
			}
		} else {
			span = &projection.Spans[i]
		}
		side.Snippets = append(side.Snippets, Snippet{DocumentID: s.DocumentID, Content: s.Content, Span: span,
			Mapping: s.Mapping, Supports: s.Supports, Contributors: s.Contributors, FullDocument: s.FullDocument,
			DeliveryUncertain: s.DeliveryUncertain, Provenance: s.Provenance, Score: s.Score, ScoreState: s.ScoreState,
			ScoreSemantics: s.ScoreSemantics, ScoreHistory: s.ScoreHistory, Rank: s.Rank})
	}
	return side
}

func validateSidecar[U any](s Sidecar[U]) error {
	if s.Schema != SidecarSchema {
		return memy.ErrUnsupported
	}
	if err := s.Scope.Validate(); err != nil {
		return err
	}
	if s.UncertaintyType == "" || !utf8.ValidString(s.Text) || s.RankPolicy != RankPolicy || s.Omissions < 0 ||
		s.Epoch > memy.MaxVersion ||
		(s.Precision != preservedPrecision && s.Precision != unavailablePrecision) ||
		len(
			s.References,
		) != len(
			s.Inputs,
		) || len(s.Inputs) != s.ProjectionCount || len(s.Snippets) != s.RenderedSnippetCount {
		return memy.ErrSchema
	}
	if err := validateInventory(s); err != nil {
		return err
	}
	seen := map[string]bool{}
	for i, ref := range s.References {
		if ref.Scope != s.Scope || ref != s.Inputs[i].Reference || seen[ref.RecordID] {
			return memy.ErrSchema
		}
		if err := (memy.RevisionRef{RecordID: ref.RecordID, Revision: ref.Revision}).Validate(); err != nil {
			return memy.ErrSchema
		}
		seen[ref.RecordID] = true
		input := s.Inputs[i]
		if err := retrieval.ValidateDocument(retrieval.Document[struct{}]{
			ID:             input.ArtifactID,
			Rank:           input.Rank,
			Score:          input.Score,
			ScoreState:     input.ScoreState,
			ScoreSemantics: input.ScoreSemantics,
			ScoreHistory:   input.ScoreHistory,
		}); err != nil {
			return memy.ErrSchema
		}
	}
	return validateSnippets(s, seen)
}

func validateSnippets[U any](s Sidecar[U], seen map[string]bool) error {
	// Truncation removes exact spans and keeps at least one rune.
	if s.Truncated && (s.Precision != unavailablePrecision || s.Text == "") {
		return memy.ErrSchema
	}
	previous := -1
	for i, snippet := range s.Snippets {
		if err := validateSnippet(s, snippet, seen); err != nil {
			return err
		}
		if i > 0 && snippet.Span != nil && !separated(s.Text, *s.Snippets[i-1].Span, *snippet.Span) {
			return memy.ErrSchema
		}
		index := snippet.Contributors[0].InputIndex
		if index <= previous {
			return memy.ErrSchema
		}
		previous = index
	}
	if s.Precision == preservedPrecision && (!boundaryPlaced(s) || !deliveryConsistent(s.Snippets)) {
		return memy.ErrSchema
	}
	return nil
}

// The renderer writes the boundary first and "\n\n" before every formatted
// snippet. Host prefixes and formatter labels may surround these bytes.
func separated(text string, previous, next source.ByteSpan) bool {
	return previous.End <= next.Start && strings.Contains(text[previous.End:next.Start], "\n\n")
}

func boundaryPlaced[U any](s Sidecar[U]) bool {
	marker, limit := s.Boundary, len(s.Text)
	if len(s.Snippets) > 0 {
		marker += "\n\n"
		limit = s.Snippets[0].Span.Start
	}
	return containsLinear(s.Text[:limit], marker)
}

// containsLinear is [strings.Contains] with a Knuth-Morris-Pratt bound. Both
// strings come from the snapshot, and a chosen marker can make the standard
// rolling hash compare almost the whole marker at every position.
func containsLinear(text, marker string) bool {
	if len(marker) == 0 || len(marker) > len(text) {
		return len(marker) == 0
	}
	borders := make([]int, len(marker))
	for i, matched := 1, 0; i < len(marker); i++ {
		for matched > 0 && marker[i] != marker[matched] {
			matched = borders[matched-1]
		}
		if marker[i] == marker[matched] {
			matched++
		}
		borders[i] = matched
	}
	for i, matched := 0, 0; i < len(text); i++ {
		for matched > 0 && text[i] != marker[matched] {
			matched = borders[matched-1]
		}
		if text[i] == marker[matched] {
			matched++
		}
		if matched == len(marker) {
			return true
		}
	}
	return false
}

// deliveryConsistent mirrors the renderer, which applies one projection to
// every snippet. Without a callback only derived text is uncertain. A mapping
// callback makes every snippet uncertain and mapped, a snippet callback makes
// every snippet uncertain and unmapped.
func deliveryConsistent(snippets []Snippet) bool {
	plain, mapped, rewritten := true, true, true
	for _, s := range snippets {
		hasMapping := s.Mapping.Text() != ""
		plain = plain && s.FullDocument != derivedText(s)
		mapped = mapped && !s.FullDocument && hasMapping
		rewritten = rewritten && !s.FullDocument && !hasMapping
	}
	return plain || mapped || rewritten
}

func derivedText(s Snippet) bool {
	return slices.ContainsFunc(s.Mapping.Fragments(), func(f source.MappedFragment) bool {
		return f.Origin == source.DerivedContent
	})
}

type extension[U any] struct{ raw json.RawMessage }

func (extension[U]) ExtensionType() string { return SidecarSchema }
func (e extension[U]) CloneExtension() contexty.Extension {
	return extension[U]{raw: slices.Clone(e.raw)}
}
func (e extension[U]) MarshalJSON() ([]byte, error) { return slices.Clone(e.raw), nil }

// Registry creates a fresh registry containing the host sidecar decoder.
func Registry[U any](uncertaintyType string) *contexty.ExtensionRegistry {
	reg := contexty.NewExtensionRegistry()
	schema, compileErr := compileWireSchema()
	reg.Register(SidecarSchema, func(data []byte) (contexty.Extension, error) {
		if compileErr != nil {
			return nil, memy.ErrSchema
		}
		if wireErr := validateWireSchema(schema, data); wireErr != nil {
			return nil, wireErr
		}
		s, err := decodeSidecar[U](data)
		if err != nil {
			return nil, err
		}
		if s.UncertaintyType != uncertaintyType || uncertaintyType == "" {
			return nil, memy.ErrUnsupported
		}
		return extension[U]{raw: slices.Clone(data)}, nil
	})
	return reg
}

func decodeSidecar[U any](data []byte) (Sidecar[U], error) {
	var out Sidecar[U]
	if err := requiredSidecarFields(data); err != nil {
		return out, err
	}
	if err := strictJSON(data, &out); err != nil {
		return out, memy.ErrSchema
	}
	// Custom codecs may accept multiple spellings of a field. Require the
	// declared JSON shape while preserving case-sensitive host map keys.
	encoded, encodeErr := json.Marshal(out)
	if encodeErr != nil || !sameJSON(data, encoded) {
		return Sidecar[U]{}, memy.ErrSchema
	}
	if err := validateSidecar(out); err != nil {
		return Sidecar[U]{}, err
	}
	digest, digestErr := sidecarDigest(out)
	if digestErr != nil || digest != out.Digest {
		return Sidecar[U]{}, memy.ErrSchema
	}
	return out, nil
}

// matchesEnvelope limits the polymorphic codec to the structure produced
// by this bridge. Compare JSON values so key order and whitespace are immaterial.
// Extensions have already passed their own schema and relational checks.
func matchesEnvelope(raw []byte, msg contexty.Message, registry *contexty.ExtensionRegistry) bool {
	expected := contexty.TextMessage(msg.Role, msg.TextContent())
	expected.ID = msg.ID
	expected.Extensions = msg.Extensions
	encoded, err := contexty.MarshalMessageJSON(expected, contexty.MessageCodec{Extensions: registry})
	if err != nil {
		return false
	}
	return sameJSON(raw, encoded)
}

// sameJSON reports whether the encoding of the decoded value keeps the stored one.
func sameJSON(stored, encoded []byte) bool {
	var left, right any
	a, b := json.NewDecoder(bytes.NewReader(stored)), json.NewDecoder(bytes.NewReader(encoded))
	a.UseNumber()
	b.UseNumber()
	return a.Decode(&left) == nil && b.Decode(&right) == nil && sameValue(left, right)
}

func sameValue(left, right any) bool {
	switch a := left.(type) {
	case map[string]any:
		b, ok := right.(map[string]any)
		return ok && maps.EqualFunc(a, b, sameValue)
	case []any:
		b, ok := right.([]any)
		return ok && slices.EqualFunc(a, b, sameValue)
	case json.Number:
		b, ok := right.(json.Number)
		return ok && sameNumber(a, b)
	default:
		return left == right
	}
}

// sameNumber ignores the spelling of a stored fraction or exponent: a store may
// rewrite 3.2e-7 as 0.00000032. A stored integer literal must keep its exact
// value, so a host type that rounds a large integer is rejected. Go encodes a
// float as its shortest decimal, so the literal may equal that decimal or the
// exact value of the float.
func sameNumber(stored, encoded json.Number) bool {
	if stored == encoded {
		return true
	}
	// Bound the encoded number too: a custom host encoder can write any exponent.
	if validateJSONScalar(encoded) != nil {
		return false
	}
	if strings.ContainsAny(stored.String(), ".eE") {
		a, storedErr := stored.Float64()
		b, encodedErr := encoded.Float64()
		return storedErr == nil && encodedErr == nil && a == b
	}
	exact, storedOK := new(big.Rat).SetString(stored.String())
	decimal, encodedOK := new(big.Rat).SetString(encoded.String())
	value, err := encoded.Float64()
	return storedOK && encodedOK && err == nil &&
		(exact.Cmp(decimal) == 0 || exact.Cmp(new(big.Rat).SetFloat64(value)) == 0)
}

// Decode requires exactly one sidecar and verifies it against the actual decoded message text.
func Decode[U any](ctx context.Context, data []byte, registry *contexty.ExtensionRegistry) (Published[U], error) {
	if err := ctx.Err(); err != nil {
		return Published[U]{}, failure("decode", err)
	}
	if len(data) > maxWireBytes || !utf8.Valid(data) || rejectDuplicateJSON(data) != nil {
		return Published[U]{}, failure("decode", memy.ErrSchema)
	}
	msg, err := contexty.UnmarshalMessageJSON(data, contexty.MessageCodec{Extensions: registry})
	if err != nil {
		return Published[U]{}, failure("codec", memy.ErrSchema)
	}
	if len(msg.Extensions) != 1 || len(msg.Parts) != 1 || strings.TrimSpace(msg.ID) == "" ||
		(msg.Role != contexty.RoleUser && msg.Role != contexty.RoleTool) {
		return Published[U]{}, failure("decode", memy.ErrSchema)
	}
	ext, ok := msg.Extensions[0].(extension[U])
	if !ok {
		return Published[U]{}, failure("decode", memy.ErrSchema)
	}
	s, err := decodeSidecar[U](ext.raw)
	if err != nil {
		return Published[U]{}, failure("sidecar", err)
	}
	part, ok := msg.Parts[0].(contexty.TextPart)
	if !ok || part.Text != s.Text || !matchesEnvelope(data, msg, registry) {
		return Published[U]{}, failure("text-binding", memy.ErrSchema)
	}
	public, err := PublicJSON(msg.Role, s.Text)
	if err != nil {
		return Published[U]{}, failure("projection", memy.ErrSchema)
	}
	if err := ctx.Err(); err != nil {
		return Published[U]{}, failure("decode", err)
	}
	return Published[U]{Message: msg, Durable: slices.Clone(data), Public: public, Evidence: s}, nil
}

func encode[M, U any](
	ctx context.Context,
	o Options[M],
	s Sidecar[U],
	projection ragycontext.Projection,
) (Published[U], error) {
	if err := ctx.Err(); err != nil {
		return Published[U]{}, err
	}
	digest, digestErr := sidecarDigest(s)
	if digestErr != nil {
		return Published[U]{}, errors.Join(memy.ErrSchema, digestErr)
	}
	s.Digest = digest
	if err := validateSidecar(s); err != nil {
		return Published[U]{}, err
	}
	raw, err := json.Marshal(s)
	if err != nil {
		return Published[U]{}, errors.Join(memy.ErrSchema, err)
	}
	msg := projection.Message
	msg.Extensions = []contexty.Extension{extension[U]{raw: raw}}
	durable, err := contexty.MarshalMessageJSON(msg, contexty.MessageCodec{Extensions: Registry[U](o.UncertaintyType)})
	if err != nil {
		return Published[U]{}, memy.ErrSchema
	}
	if len(durable) > o.Message.Limits.JSONBytes {
		return Published[U]{}, memy.ErrBudget
	}
	decoded, err := Decode[U](ctx, durable, Registry[U](o.UncertaintyType))
	if err != nil {
		return Published[U]{}, err
	}
	if string(decoded.Public) != projection.Public {
		return Published[U]{}, memy.ErrSchema
	}
	return decoded, nil
}

func strictJSON(data []byte, out any) error {
	if len(data) > maxWireBytes {
		return memy.ErrBudget
	}
	if err := rejectDuplicateJSON(data); err != nil {
		return err
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(out); err != nil {
		return err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return memy.ErrSchema
	}
	return nil
}

func rejectDuplicateJSON(data []byte) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	if err := jsonValue(dec, 0); err != nil {
		return err
	}
	if _, err := dec.Token(); err != io.EOF {
		return memy.ErrSchema
	}
	return nil
}
func jsonValue(d *json.Decoder, depth int) error {
	if depth > maxJSONDepth {
		return memy.ErrSchema
	}
	token, tokenErr := d.Token()
	if tokenErr != nil {
		return tokenErr
	}
	delim, ok := token.(json.Delim)
	if !ok {
		return validateJSONScalar(token)
	}
	seen := map[string]bool{}
	for d.More() {
		if delim == '{' {
			if keyErr := jsonKey(d, seen); keyErr != nil {
				return keyErr
			}
		}
		if valueErr := jsonValue(d, depth+1); valueErr != nil {
			return valueErr
		}
	}
	end, endErr := d.Token()
	if endErr != nil {
		return endErr
	}
	if (delim == '{' && end != json.Delim('}')) || (delim == '[' && end != json.Delim(']')) {
		return memy.ErrSchema
	}
	return nil
}

// validateJSONScalar bounds the exact fraction that JSON Schema later builds
// from a number. A literal that underflows to zero can hide a huge exponent.
func validateJSONScalar(token any) error {
	if number, ok := token.(json.Number); ok {
		value, numberErr := number.Float64()
		if numberErr != nil || math.IsInf(value, 0) || len(number) > maxNumberBytes ||
			(value == 0 && !zeroLiteral(number.String())) {
			return memy.ErrSchema
		}
	}
	return nil
}

func zeroLiteral(number string) bool {
	if exponent := strings.IndexAny(number, "eE"); exponent >= 0 {
		number = number[:exponent]
	}
	return !strings.ContainsAny(number, "123456789")
}
func jsonKey(d *json.Decoder, seen map[string]bool) error {
	key, keyErr := d.Token()
	if keyErr != nil {
		return keyErr
	}
	name, ok := key.(string)
	if !ok || seen[name] {
		return memy.ErrSchema
	}
	seen[name] = true
	return nil
}

func requiredSidecarFields(data []byte) error {
	if len(data) > maxWireBytes {
		return memy.ErrBudget
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return memy.ErrSchema
	}
	for _, name := range []string{"uncertainty_type", "schema", "scope", "epoch", "text", "rank_policy", "references", "inputs", "snippets", "coverage", "progress", "partial", "omissions", "truncated", "precision", "resource", "diagnostics", "boundary"} {
		if _, ok := fields[name]; !ok {
			return memy.ErrSchema
		}
	}
	return nil
}

func validateSnippet[U any](s Sidecar[U], snippet Snippet, seen map[string]bool) error {
	if !seen[snippet.DocumentID] || len(snippet.Contributors) != 1 {
		return memy.ErrSchema
	}
	d := retrieval.Document[struct{}]{ID: snippet.DocumentID, Content: snippet.Content, Score: snippet.Score,
		ScoreState: snippet.ScoreState, ScoreSemantics: snippet.ScoreSemantics, ScoreHistory: snippet.ScoreHistory,
		Rank: snippet.Rank, SourceMapping: snippet.Mapping, SourceSupports: snippet.Supports}
	if err := retrieval.ValidateDocument(d); err != nil {
		return memy.ErrSchema
	}
	if !snippetPlaced(s, snippet) {
		return memy.ErrSchema
	}
	if snippet.FullDocument && derivedText(snippet) {
		return memy.ErrSchema
	}
	c := snippet.Contributors[0]
	if c.FullDocument != snippet.FullDocument || c.DeliveryUncertain != snippet.DeliveryUncertain ||
		c.FullDocument == c.DeliveryUncertain {
		return memy.ErrSchema
	}
	if c.InputIndex < 0 || c.InputIndex >= len(s.Inputs) {
		return memy.ErrSchema
	}
	input := s.Inputs[c.InputIndex]
	// The renderer uses the input position for unranked documents; retain native zero in Input.
	renderedRank := input.Rank
	if renderedRank == 0 {
		renderedRank = c.InputIndex + 1
	}
	if s.Precision == unavailablePrecision &&
		(snippet.FullDocument || !snippet.DeliveryUncertain || c.FullDocument || !c.DeliveryUncertain) {
		return memy.ErrSchema
	}
	if input.Reference.RecordID != snippet.DocumentID || renderedRank != snippet.Rank || input.Score != snippet.Score ||
		input.ScoreState != snippet.ScoreState ||
		input.ScoreSemantics != snippet.ScoreSemantics ||
		!slices.Equal(input.ScoreHistory, snippet.ScoreHistory) {
		return memy.ErrSchema
	}
	return validateSnippetSources(s.Scope, snippet, input.Sources)
}

// snippetPlaced checks nonblank content, renderer supports and the declared precision.
func snippetPlaced[U any](s Sidecar[U], snippet Snippet) bool {
	if strings.TrimSpace(snippet.Content) == "" || !retainsSupports(snippet) {
		return false
	}
	if snippet.Span == nil {
		return s.Precision == unavailablePrecision
	}
	return s.Precision == preservedPrecision && spanHolds(s.Text, *snippet.Span, snippet.Content)
}

// spanHolds checks bounds, code point boundaries and bytes of one span. The
// whole text is validated as UTF-8 once in validateSidecar, so the cost is the
// span length rather than the text length.
func spanHolds(text string, span source.ByteSpan, content string) bool {
	return span.Start >= 0 && span.Start < span.End && span.End <= len(text) &&
		utf8.RuneStart(text[span.Start]) && (span.End == len(text) || utf8.RuneStart(text[span.End])) &&
		text[span.Start:span.End] == content
}

// The renderer unions document and mapping locators without repetition.
func retainsSupports(snippet Snippet) bool {
	seen := make(map[source.Locator]bool, len(snippet.Supports))
	for _, loc := range snippet.Supports {
		if seen[loc] {
			return false
		}
		seen[loc] = true
	}
	for _, loc := range snippet.Mapping.Supports() {
		if !seen[loc] {
			return false
		}
	}
	return true
}

func compileWireSchema() (*jsonschema.Schema, error) {
	value, err := jsonschema.UnmarshalJSON(bytes.NewReader(wireSchema))
	if err != nil {
		return nil, err
	}
	compiler := jsonschema.NewCompiler()
	if err := compiler.AddResource("urn:host:retrieval-context:1", value); err != nil {
		return nil, err
	}
	return compiler.Compile("urn:host:retrieval-context:1")
}
func validateWireSchema(schema *jsonschema.Schema, data []byte) error {
	// Bound numbers and depth before the schema expands them: a host may call the
	// exported registry through the message codec without Decode.
	if len(data) > maxWireBytes || !utf8.Valid(data) || rejectDuplicateJSON(data) != nil {
		return memy.ErrSchema
	}
	value, err := jsonschema.UnmarshalJSON(bytes.NewReader(data))
	if err != nil {
		return memy.ErrSchema
	}
	if err := schema.Validate(value); err != nil {
		return memy.ErrSchema
	}
	return nil
}

func canonicalSources[P, R any](r memy.Record[P, R]) []SourceIdentity {
	sources := make([]SourceIdentity, 0, len(r.Provenance.Sources))
	for _, s := range r.Provenance.Sources {
		sources = append(sources, SourceIdentity{ID: s.ID, Revision: s.Revision})
	}
	return sources
}

// validateSnippetSources indexes input sources once, so the cost is linear in
// supports plus sources rather than their product.
func validateSnippetSources(scope memy.Scope, snippet Snippet, sources []SourceIdentity) error {
	known := make(map[SourceIdentity]struct{}, len(sources))
	for _, identity := range sources {
		known[identity] = struct{}{}
	}
	for _, loc := range append(snippet.Mapping.Supports(), snippet.Supports...) {
		_, exists := known[SourceIdentity{ID: loc.Reference.Source, Revision: loc.Reference.Revision}]
		if loc.Reference.Namespace != scope.Key() || !exists {
			return memy.ErrSchema
		}
	}
	return nil
}

// Packing measures the boundary once and each nonblank attempt once.
// A resource rejection consumes a measurement without adding a snippet.
func validPacking(r retrieval.ArtifactResourceUsage, inputs, rendered int) bool {
	if strings.TrimSpace(r.Unit) == "" || strings.TrimSpace(r.Profile) == "" || r.MaxCandidates < 1 ||
		r.Measurements < 1 || r.Measurements > r.MaxMeasurements || inputs > r.MaxCandidates ||
		r.Limit <= 0 || r.Used < 0 || r.Used > r.Limit || r.MaxOutputBytes <= 0 {
		return false
	}
	attempts := r.Measurements - 1
	if attempts < rendered || attempts > inputs {
		return false
	}
	switch r.Packing {
	case retrieval.ArtifactPackingComplete:
		return attempts == rendered
	case retrieval.ArtifactPackingResourceLimited:
		return attempts > rendered
	case retrieval.ArtifactPackingMeasurementLimited:
		return r.Measurements == r.MaxMeasurements && attempts < inputs
	default:
		return false
	}
}

func validateInventory[U any](s Sidecar[U]) error {
	if s.Boundary == "" || len(s.Inputs) > memy.MaxSearchCandidates ||
		!validPacking(s.Resource, len(s.Inputs), len(s.Snippets)) ||
		!stoppedBeforeInput(s) ||
		s.Resource.MaxOutputBytes < renderedLowerBound(s) {
		return memy.ErrSchema
	}
	if !coverageAdmitted(s.Coverage, len(s.Inputs) > 0) {
		return memy.ErrSchema
	}
	p := s.Progress
	if p.CanonicalFiltered != 0 || p.RankingOmitted != 0 || p.CanonicalChecked != len(s.Inputs) ||
		p.ReturnedCandidates != len(s.Inputs) || p.CandidatesTruncated {
		return memy.ErrSchema
	}
	for i := range s.Inputs {
		input := &s.Inputs[i]
		if len(input.Sources) == 0 || !canonicalIdentifier(input.Extractor) ||
			slices.ContainsFunc(input.Sources, func(source SourceIdentity) bool {
				return !canonicalIdentifier(source.ID) || !canonicalIdentifier(source.Revision)
			}) {
			return memy.ErrSchema
		}
	}
	if !rankOrderPossible(s.Inputs) {
		return memy.ErrSchema
	}
	return nil
}

// coverageAdmitted mirrors memy's search admission: distinct named backends with
// a known status, at least one of them available. Every input carries a signal
// from the retrieval backend, so that one must be available when inputs exist.
func coverageAdmitted(coverage []memy.Coverage, signaled bool) bool {
	if len(coverage) == 0 || len(coverage) > memy.MaxSearchBackends {
		return false
	}
	available := make(map[string]bool, len(coverage))
	for _, c := range coverage {
		if _, repeated := available[c.Backend]; repeated || !canonicalIdentifier(c.Backend) {
			return false
		}
		switch c.Status {
		case "ready", "degraded", "pending", "eventual", unavailableStatus:
			available[c.Backend] = c.Status != unavailableStatus
		default:
			return false
		}
	}
	if signaled {
		return available[searchBackend]
	}
	return slices.ContainsFunc(coverage, func(c memy.Coverage) bool { return c.Status != unavailableStatus })
}

// rankOrderPossible reports whether some batch could produce this input order.
// The adapter score 1/ordinal orders inputs through memy.ScoreRanker, descending,
// then by canonical ID. v0.11.1 compared integer ordinals instead; the two differ
// only where distinct ranks round to one score.
func rankOrderPossible[U any](inputs []Input[U]) bool {
	return batchOrder(inputs, func(previous, current int) int {
		return cmp.Compare(1/float64(current), 1/float64(previous))
	}) || batchOrder(inputs, cmp.Compare[int])
}

// batchOrder assigns every rank-zero input the smallest batch position that keeps
// the order. Positions are distinct and at most len(inputs); a smaller position
// never constrains later inputs more, so failure means that no batch exists.
func batchOrder[U any](inputs []Input[U], compare func(previous, current int) int) bool {
	previous, position := 0, 0
	for i := range inputs {
		ordinal := inputs[i].Rank
		tieAllowed := i > 0 && inputs[i].Reference.RecordID > inputs[i-1].Reference.RecordID
		if ordinal == 0 {
			ordinal = max(previous, position+1)
			if ordinal == previous && !tieAllowed {
				ordinal++
			}
			position = ordinal
			if position > len(inputs) {
				return false
			}
		}
		if i > 0 {
			if order := compare(previous, ordinal); order > 0 || (order == 0 && !tieAllowed) {
				return false
			}
		}
		previous = ordinal
	}
	return true
}

// canonicalIdentifier mirrors memy's admission rule for extractor, source and backend identities.
func canonicalIdentifier(value string) bool {
	return strings.TrimSpace(value) != "" && len(value) <= 1024 && !strings.ContainsRune(value, 0)
}

// Once the measurement budget is spent, any remaining candidate makes the
// packing measurement-limited, so other statuses at the limit end after the
// last measured candidate.
func stoppedBeforeInput[U any](s Sidecar[U]) bool {
	last := -1
	if n := len(s.Snippets); n > 0 {
		contributors := s.Snippets[n-1].Contributors
		if len(contributors) != 1 {
			return false
		}
		last = contributors[0].InputIndex
	}
	r := s.Resource
	if r.Packing == retrieval.ArtifactPackingMeasurementLimited {
		return last < len(s.Inputs)-1
	}
	rejected := r.Measurements-1 > len(s.Snippets)
	return r.Measurements < r.MaxMeasurements || last == len(s.Inputs)-1 || rejected
}

// The returned rendered text contains the boundary and, for each snippet, a
// separator plus its unchanged content. Formatter labels only add bytes.
func renderedLowerBound[U any](s Sidecar[U]) int {
	total := len(s.Boundary)
	for _, snippet := range s.Snippets {
		total += 2 + len(snippet.Content)
	}
	if n := len(s.Snippets); n > 0 && s.Precision == preservedPrecision &&
		s.Snippets[0].Span != nil && s.Snippets[n-1].Span != nil {
		total = max(total, len(s.Boundary)+2+s.Snippets[n-1].Span.End-s.Snippets[0].Span.Start)
	}
	return total
}
func sidecarDigest[U any](s Sidecar[U]) (string, error) {
	s.Digest = ""
	data, err := json.Marshal(s)
	if err != nil {
		return "", err
	}
	hash := sha256.Sum256(data)
	return hex.EncodeToString(hash[:]), nil
}
