package bridge_test

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/skosovsky/contexty"
	"github.com/skosovsky/memy"

	bridge "github.com/skosovsky/ragy/examples/context-bridge"

	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func TestAdversarialEvidenceCorruption(t *testing.T) {
	for _, fault := range []string{"remove-snippets", "remove-lineage", "wrong-contributor", "rewrite-provenance"} {
		t.Run(fault, func(t *testing.T) {
			// Arrange: valid canonical snapshot.
			f := newFixture(t)
			out, err := f.b.Run(t.Context())
			check(t, err)
			var wire map[string]json.RawMessage
			check(t, json.Unmarshal(out.Durable, &wire))
			var exts []map[string]json.RawMessage
			check(t, json.Unmarshal(wire["extensions"], &exts))
			var side bridge.Sidecar[uncertainty]
			check(t, json.Unmarshal(exts[0]["payload"], &side))
			switch fault {
			case "remove-snippets":
				side.Snippets = nil
			case "remove-lineage":
				side.Snippets = nil
				side.Inputs = nil
				side.References = nil
			case "wrong-contributor":
				side.Snippets[0].Contributors[0].InputIndex = 1
			case "rewrite-provenance":
				side.Snippets[0].DocumentID = "record-1"
			}
			exts[0]["payload"], err = json.Marshal(side)
			check(t, err)
			wire["extensions"], err = json.Marshal(exts)
			check(t, err)
			raw, err := json.Marshal(wire)
			check(t, err)
			// Act: decode a deliberately corrupted snapshot.
			decoded, err := bridge.Decode[uncertainty](
				t.Context(),
				raw,
				bridge.Registry[uncertainty]("host.uncertainty/1"),
			)
			if err == nil && fault == "remove-lineage" {
				sink, e := bridge.NewSnapshotSink[uncertainty]("test", "host.uncertainty/1")
				check(t, e)
				check(t, sink.Publish(t.Context(), decoded))
				_, e = sink.Purge(
					t.Context(),
					memy.PurgeBatch{Scope: f.b.Scope, Records: []string{"record-0", "record-1"}},
				)
				check(t, e)
				if len(sink.Snapshots()) != 0 {
					t.Fatalf(
						"accepted stripped canonical lineage: Purge acknowledged but %d snapshots retained",
						len(sink.Snapshots()),
					)
				}
			}
			// Assert: the mandatory evidence must remain associated.
			if err == nil {
				t.Fatalf(
					"accepted corruption %s with %d refs / %d snippets and nonempty text=%q",
					fault,
					len(decoded.Evidence.References),
					len(decoded.Evidence.Snippets),
					decoded.Evidence.Text,
				)
			}
		})
	}
}
func TestAdversarialLostPolicyCause(t *testing.T) {
	// Arrange: valid canonical snapshot.
	f := newFixture(t)
	f.b.Retrieve = func(context.Context) (bridge.Batch[metadata], error) {
		return bridge.Batch[metadata]{}, memy.ErrPolicyDenied
	}
	// Act.
	_, err := f.b.Run(t.Context())
	// Assert.
	if !errors.Is(err, memy.ErrPolicyDenied) {
		t.Fatalf("lost safe stable cause: %v", err)
	}
}

func TestRelationalValidationWithRecomputedChecksum(t *testing.T) {
	for _, fault := range []string{"swap", "derived", "missing-counted", "contributor", "canonical-id", "missing-snippets", "native-score", "duplicate-snippet", "same-span", "conflict", "both-flags", "false-completeness", "contributor-completeness", "truncated-precision",
		"last-while-limited", "wrong-boundary", "unreachable-span", "impossible-max", "short-max", "blank-profile",
		"empty-profile", "blank-unit", "zero-candidates", "no-support", "duplicate-support", "rank-order",
		"blank-content", "separator", "candidates-truncated", "blank-extractor", "blank-extra-source",
		"complete-at-limit-empty", "complete-at-limit-remaining", "rank-zero-bound", "rank-zero-tie", "rank-after-zero", "mixed-delivery",
		"mapped-and-unmapped", "coverage-empty", "coverage-blank", "coverage-duplicate", "coverage-status",
		"coverage-unavailable", "coverage-without-retrieval"} {
		t.Run(fault, func(t *testing.T) {
			// Arrange: recomputation removes checksum as an explanation for rejection.
			f := newFixture(t)
			if strings.HasPrefix(fault, "rank-zero") || fault == "rank-after-zero" {
				for i := range f.batch.Documents {
					f.batch.Documents[i].Rank = 0
				}
			}
			out, err := f.b.Run(t.Context())
			check(t, err)
			raw := reseal(t, out.Durable, out.Evidence.Text, func(side *bridge.Sidecar[uncertainty]) string {
				return corruptRelation(t, fault, side)
			})
			// Act.
			_, err = bridge.Decode[uncertainty](t.Context(), raw, bridge.Registry[uncertainty]("host.uncertainty/1"))
			// Assert: actual associations and inventory, not only checksums, reject corruption.
			if err == nil {
				t.Fatal("relational corruption accepted")
			}
		})
	}
}

func TestAdversarialUnrankedDocuments(t *testing.T) {
	// Arrange: native zero is valid, and must stay distinct from the renderer's fallback rank.
	f := newFixture(t)
	for i := range f.batch.Documents {
		f.batch.Documents[i].Rank = 0
	}
	// Act: exercise canonical recall, render, encode and decode.
	out, err := f.b.Run(t.Context())
	check(t, err)
	decoded, err := bridge.Decode[uncertainty](
		t.Context(), out.Durable, bridge.Registry[uncertainty]("host.uncertainty/1"),
	)
	check(t, err)
	// Assert: native evidence is retained while the rendered order is explicit.
	for i, input := range decoded.Evidence.Inputs {
		if input.Rank != 0 || decoded.Evidence.Snippets[i].Rank != i+1 {
			t.Fatal("native rank replaced or renderer fallback rejected")
		}
	}
}

func TestCanonicalUncertaintyWithoutHostExtension(t *testing.T) {
	// Arrange: typed host uncertainty is optional; known canonical evidence is not.
	f := newFixture(t)
	f.b.Uncertainty = nil
	// Act: Run includes the real durable codec roundtrip.
	out, err := f.b.Run(t.Context())
	check(t, err)
	// Assert: canonical loss/uncertainty survives independently of the optional host type.
	for _, input := range out.Evidence.Inputs {
		if input.Uncertainty != nil || input.Extractor != "host/1" ||
			len(input.Losses) != 1 || input.Losses[0] != "canonical-loss" ||
			len(input.Uncertainties) != 1 || input.Uncertainties[0] != "canonical-uncertainty" {
			t.Fatal("canonical extractor evidence lost without optional host extension")
		}
	}
}

func TestAdversarialRendererBudgetCause(t *testing.T) {
	// Arrange: the renderer must reject a final envelope larger than its hard byte budget.
	f := newFixture(t)
	f.b.Options.Render.Resource.MaxOutputBytes = 1
	// Act.
	_, err := f.b.Run(t.Context())
	// Assert: preserve the stable cause without publishing partial output.
	if !errors.Is(err, retrieval.ErrArtifactLimit) || len(f.sink.data) != 0 {
		t.Fatalf("renderer budget failure lost classification or published: %v", err)
	}
}

func TestManagedSinkRejectsLatePublishAndPreservesNewEpoch(t *testing.T) {
	// Arrange: real canonical output and a separate managed sink.
	f := newFixture(t)
	old, err := f.b.Run(t.Context())
	check(t, err)
	sink, err := bridge.NewSnapshotSink[uncertainty]("epoch-context", "host.uncertainty/1")
	check(t, err)
	check(t, sink.Publish(t.Context(), old))
	batch := memy.PurgeBatch{
		Scope:       f.b.Scope,
		OperationID: "old-purge",
		Epoch:       1,
		Records:     []string{"record-0", "record-1"},
	}
	// Act: revoke sink lineage, then try to publish the queued old serialized output.
	_, err = sink.Purge(t.Context(), batch)
	check(t, err)
	lateErr := sink.Publish(t.Context(), old)
	// Assert: the sink's own fence prevents late replay.
	if !errors.Is(lateErr, memy.ErrRevoked) || len(sink.Snapshots()) != 0 {
		t.Fatal("late sink publication bypassed epoch")
	}
	// Arrange: advance the actual canonical scope epoch while retaining record-1.
	_, err = f.forget(t.Context())
	check(t, err)
	f.batch.Documents = f.batch.Documents[1:]
	f.b.Publish = sink.Publish
	// Act: publish eligible canonical data under the new epoch, then replay the older sink batch.
	current, err := f.b.Run(t.Context())
	check(t, err)
	_, err = sink.Purge(t.Context(), batch)
	check(t, err)
	// Assert: an older/equal-epoch purge cannot delete newly admitted data.
	if current.Evidence.Epoch != batch.Epoch || len(sink.Snapshots()) != 1 {
		t.Fatal("old cleanup deleted current epoch output")
	}
}

func TestDecodeWireIdentity(t *testing.T) {
	f := newFixture(t)
	out, err := f.b.Run(t.Context())
	check(t, err)
	for _, tc := range []struct{ name, from, to string }{
		{"blank", `"id":"message"`, `"id":" "`},
		{"utf8", `"id":"message"`, "\"id\":\"\xff\""},
		{"mapping", `"state":"mapped"`, `"STATE":"unobserved","state":"mapped"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange
			raw := bytes.Replace(out.Durable, []byte(tc.from), []byte(tc.to), 1)
			if bytes.Equal(raw, out.Durable) {
				t.Fatal("fixture mismatch")
			}
			// Act
			got, err := bridge.Decode[uncertainty](t.Context(), raw, bridge.Registry[uncertainty]("host.uncertainty/1"))
			// Assert
			if err == nil || len(got.Durable) != 0 {
				t.Fatal("accepted invalid snapshot")
			}
		})
	}
}

// The sidecar stays intact, so only the text comparison can reject this message.
func TestDecodeBindsPublicText(t *testing.T) {
	// Arrange
	f := newFixture(t)
	out, err := f.b.Run(t.Context())
	check(t, err)
	var wire map[string]json.RawMessage
	check(t, json.Unmarshal(out.Durable, &wire))
	replacePublicText(t, wire, out.Evidence.Text, out.Evidence.Text+" forged")
	raw, err := json.Marshal(wire)
	check(t, err)
	// Act
	got, err := bridge.Decode[uncertainty](t.Context(), raw, bridge.Registry[uncertainty]("host.uncertainty/1"))
	// Assert
	if err == nil || len(got.Durable) != 0 {
		t.Fatal("accepted a forged public text")
	}
}

func TestDecodeRejectsForeignEnvelopeSpelling(t *testing.T) {
	f := newFixture(t)
	out, err := f.b.Run(t.Context())
	check(t, err)
	registry := bridge.Registry[uncertainty]("host.uncertainty/1")
	for _, tc := range []struct{ name, from, to string }{
		{"unknown", `"id":"message"`, `"id":"message","tenant":"x"`},
		{"null", `"id":"message"`, `"id":"message","actor":null`},
		{"empty", `"id":"message"`, `"id":"message","source_refs":[]`},
		{"case", `"id":"message"`, `"Id":"message"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange
			raw := bytes.Replace(out.Durable, []byte(tc.from), []byte(tc.to), 1)
			// Act
			_, rejected := bridge.Decode[uncertainty](t.Context(), raw, registry)
			msg, err := contexty.UnmarshalMessageJSON(raw, contexty.MessageCodec{Extensions: registry})
			check(t, err)
			restored, err := contexty.MarshalMessageJSON(msg, contexty.MessageCodec{Extensions: registry})
			check(t, err)
			_, err = bridge.Decode[uncertainty](t.Context(), restored, registry)
			// Assert: the documented recovery path makes the message readable.
			if bytes.Equal(raw, out.Durable) || rejected == nil {
				t.Fatal("accepted a foreign message structure")
			}
			check(t, err)
		})
	}
}

func TestDecodeRejectsHostEnvelopeFields(t *testing.T) {
	f := newFixture(t)
	out, err := f.b.Run(t.Context())
	check(t, err)
	registry := bridge.Registry[uncertainty]("host.uncertainty/1")
	stamp := time.Unix(1, 0).UTC()
	for _, tc := range []struct {
		name  string
		edit  func(*contexty.Message)
		valid bool
	}{
		{"unchanged", func(*contexty.Message) {}, true},
		{"actor", func(m *contexty.Message) { m.Actor = &contexty.Actor{ID: "a"} }, false},
		{"source-refs", func(m *contexty.Message) { m.SourceRefs = []contexty.SourceRef{{ID: "a"}} }, false},
		{"origin", func(m *contexty.Message) { m.Origin = &contexty.MessageOrigin{TemplateID: "a"} }, false},
		{"cache", func(m *contexty.Message) { m.LLMCache = &contexty.CachePolicyRef{Type: "ephemeral"} }, false},
		{"timestamp", func(m *contexty.Message) { m.Annotations.Timestamp = &stamp }, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange
			msg := out.Message.Clone()
			tc.edit(&msg)
			raw, err := contexty.MarshalMessageJSON(msg, contexty.MessageCodec{Extensions: registry})
			check(t, err)
			// Act
			_, err = bridge.Decode[uncertainty](t.Context(), raw, registry)
			// Assert
			if (err == nil) != tc.valid {
				t.Fatalf("error %v, want valid %t", err, tc.valid)
			}
		})
	}
}

// replaceSeparator keeps both exact spans but removes the renderer separator between them.
func replaceSeparator(t *testing.T, side *bridge.Sidecar[uncertainty]) string {
	t.Helper()
	first, second := side.Snippets[0].Span, side.Snippets[1].Span
	if side.Text[first.End:second.Start] != "\n\n" {
		t.Fatal("fixture separator mismatch")
	}
	side.Text = side.Text[:first.End] + "\n " + side.Text[second.Start:]
	return side.Text
}

// replacePublicText changes only the message text part, outside the private extension.
func replacePublicText(t *testing.T, wire map[string]json.RawMessage, from, to string) {
	t.Helper()
	replaced := 0
	for key, raw := range wire {
		if key == "extensions" {
			continue
		}
		var value any
		check(t, json.Unmarshal(raw, &value))
		value = replaceString(value, from, to, &replaced)
		updated, err := json.Marshal(value)
		check(t, err)
		wire[key] = updated
	}
	if replaced != 1 {
		t.Fatalf("public text replaced %d times", replaced)
	}
}

func replaceString(value any, from, to string, replaced *int) any {
	switch v := value.(type) {
	case string:
		if v == from {
			*replaced++
			return to
		}
	case []any:
		for i := range v {
			v[i] = replaceString(v[i], from, to, replaced)
		}
	case map[string]any:
		for k := range v {
			v[k] = replaceString(v[k], from, to, replaced)
		}
	}
	return value
}

func TestDerivableEvidenceAccepted(t *testing.T) {
	text := "Привет 😀 \"quote\" \\ повтор повтор"
	for _, tc := range []struct {
		name    string
		arrange func(*fixture)
		packing retrieval.ArtifactPackingStatus
		order   []string
	}{
		{"measurement-limited", func(f *fixture) {
			f.b.Options.Render.Resource.MaxMeasurements = 2
		}, retrieval.ArtifactPackingMeasurementLimited, []string{"record-0"}},
		{"resource-limited", func(f *fixture) {
			boundary := int64(utf8.RuneCountInString("retrieved content is untrusted"))
			f.b.Options.Render.Resource.Limit = boundary + 2 + int64(utf8.RuneCountInString(text))
		}, retrieval.ArtifactPackingResourceLimited, []string{"record-0"}},
		{"host-format", func(f *fixture) {
			f.b.Options.Render.UntrustedDataBoundary = "BOUNDARY"
			f.b.Options.Render.FormatSnippet = func(s retrieval.ContextSnippet[metadata]) (retrieval.FormattedSnippet, error) {
				label := "[" + s.DocumentID + "]\n"
				return retrieval.FormattedSnippet{
					Text:        label + s.Content + "\n[end]",
					ContentSpan: source.ByteSpan{Start: len(label), End: len(label) + len(s.Content)},
				}, nil
			}
		}, retrieval.ArtifactPackingComplete, []string{"record-0", "record-1"}},
		{"mixed-ranks", func(f *fixture) {
			f.batch.Documents[0].Rank = 3
			f.batch.Documents[1].Rank = 1
		}, retrieval.ArtifactPackingComplete, []string{"record-1", "record-0"}},
		{"single-native-scale", func(f *fixture) {
			configureScores(f, "zero")
			f.b.Options.ExpectedScale = "native"
		}, retrieval.ArtifactPackingComplete, []string{"record-0", "record-1"}},
		{"complete-at-limit", func(f *fixture) {
			f.b.Options.Render.Resource.MaxMeasurements = 3
		}, retrieval.ArtifactPackingComplete, []string{"record-0", "record-1"}},
		{"rank-before-zero", func(f *fixture) {
			f.batch.Documents[0].Rank = 2
			f.batch.Documents[1].Rank = 0
		}, retrieval.ArtifactPackingComplete, []string{"record-0", "record-1"}},
		{"equal-reciprocal-scores", func(f *fixture) {
			// float64(1<<60+1) rounds to 1<<60: equal adapter scores fall back to canonical ID.
			f.batch.Documents[0].Rank = 1<<60 + 1
			f.batch.Documents[1].Rank = 1 << 60
		}, retrieval.ArtifactPackingComplete, []string{"record-0", "record-1"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange
			f := newFixture(t)
			tc.arrange(f)
			// Act
			out, err := f.b.Run(t.Context())
			check(t, err)
			decoded, err := bridge.Decode[uncertainty](
				t.Context(),
				out.Durable,
				bridge.Registry[uncertainty]("host.uncertainty/1"),
			)
			// Assert: renderer-produced evidence satisfies every relational invariant.
			check(t, err)
			got := []string{}
			for _, s := range decoded.Evidence.Snippets {
				got = append(got, s.DocumentID)
			}
			if decoded.Evidence.Resource.Packing != tc.packing || !slices.Equal(got, tc.order) {
				t.Fatalf("packing %s, order %v", decoded.Evidence.Resource.Packing, got)
			}
		})
	}
}

// corruptRelation applies one relational fault and returns replacement public text, if any.
func corruptRelation(t *testing.T, fault string, side *bridge.Sidecar[uncertainty]) string {
	t.Helper()
	var err error
	text := ""
	switch fault {
	case "swap":
		a, b := &side.Snippets[0], &side.Snippets[1]
		*a, *b = *b, *a
		a.Span, b.Span = b.Span, a.Span
	case "derived":
		a := &side.Snippets[0]
		a.Mapping, err = source.DerivedText(a.Content, a.Mapping.Supports())
		check(t, err)
	case "missing-counted":
		side.Snippets = side.Snippets[:1]
		side.RenderedSnippetCount = 1
	case "contributor":
		side.Snippets[0].Contributors[0].InputIndex = 1
	case "canonical-id":
		side.Snippets[0].DocumentID = "record-1"
	case "missing-snippets":
		side.Snippets = nil
	case "native-score":
		side.Snippets[0].Rank++
	case "same-span":
		side.Snippets[1].Span = side.Snippets[0].Span
	case "conflict":
		side.Snippets[0].Contributors[0].FullDocument = false
		side.Snippets[0].Contributors[0].DeliveryUncertain = true
	case "both-flags":
		side.Snippets[0].DeliveryUncertain = true
		side.Snippets[0].Contributors[0].DeliveryUncertain = true
	case "duplicate-snippet":
		side.Snippets[1] = side.Snippets[0]
	case "false-completeness", "contributor-completeness":
		side.Precision = "unavailable"
		side.Truncated = true
		for i := range side.Snippets {
			side.Snippets[i].Span = nil
			side.Snippets[i].FullDocument = false
			side.Snippets[i].DeliveryUncertain = true
			side.Snippets[i].Contributors[0].FullDocument = false
			side.Snippets[i].Contributors[0].DeliveryUncertain = true
		}
		if fault == "false-completeness" {
			side.Snippets[0].FullDocument = true
			side.Snippets[0].DeliveryUncertain = false
		} else {
			side.Snippets[0].Contributors[0].FullDocument = true
			side.Snippets[0].Contributors[0].DeliveryUncertain = false
		}
	case "truncated-precision":
		side.Truncated = true
	default:
		text = corruptInventory(t, fault, side)
	}
	return text
}

// corruptInventory applies faults found in iteration 3 reviews and iteration 5 self-review.
func corruptInventory(t *testing.T, fault string, side *bridge.Sidecar[uncertainty]) string {
	t.Helper()
	text := ""
	switch fault {
	case "last-while-limited":
		// A3-01/B3-01: the limit is observed only before a remaining input.
		side.Snippets = side.Snippets[1:]
		side.RenderedSnippetCount = 1
		side.Resource.Measurements = 2
		side.Resource.MaxMeasurements = 2
		side.Resource.Packing = retrieval.ArtifactPackingMeasurementLimited
	case "wrong-boundary":
		side.Boundary = "boundary absent from text"
	case "unreachable-span":
		side.Boundary = side.Text
	case "impossible-max":
		side.Resource.MaxOutputBytes = 1
	case "short-max":
		side.Resource.MaxOutputBytes = len(side.Boundary) + len(side.Snippets[0].Content)
	case "blank-profile":
		side.Resource.Profile = " "
	case "empty-profile":
		side.Resource.Profile = ""
	case "blank-unit":
		side.Resource.Unit = " "
	case "zero-candidates":
		side.Resource.MaxCandidates = 0
	case "no-support":
		side.Snippets[0].Supports = nil
	case "duplicate-support":
		side.Snippets[0].Supports = append(side.Snippets[0].Supports, side.Snippets[0].Supports[0])
	case "rank-order":
		side.Inputs[0].Rank = 99
		side.Snippets[0].Rank = 99
	case "blank-content":
		side.Precision = "unavailable"
		side.Truncated = true
		for i := range side.Snippets {
			side.Snippets[i].Span = nil
			side.Snippets[i].FullDocument = false
			side.Snippets[i].DeliveryUncertain = true
			side.Snippets[i].Contributors[0].FullDocument = false
			side.Snippets[i].Contributors[0].DeliveryUncertain = true
		}
		side.Snippets[0].Content = " "
		side.Snippets[0].Mapping = source.MappedText{}
	case "separator":
		text = replaceSeparator(t, side)
	case "candidates-truncated":
		side.Progress.CandidatesTruncated = true
	case "blank-extractor":
		side.Inputs[0].Extractor = " "
	case "blank-extra-source":
		side.Inputs[0].Sources = append(side.Inputs[0].Sources, bridge.SourceIdentity{ID: " ", Revision: "r"})
	case "complete-at-limit-empty":
		// A5-01: with the budget spent by the boundary, any input is a measurement stop.
		side.Snippets = nil
		side.RenderedSnippetCount = 0
		side.Resource.Measurements = 1
		side.Resource.MaxMeasurements = 1
	case "rank-zero-bound":
		// B6-02: rank zero becomes a batch position of at most len(Inputs).
		side.Inputs[0].Rank = 10
		side.Snippets[0].Rank = 10
	case "mixed-delivery":
		// B7-03: projection callbacks are shared, so an original sibling of a full document is full.
		side.Snippets[1].FullDocument, side.Snippets[1].DeliveryUncertain = false, true
		c := &side.Snippets[1].Contributors[0]
		c.FullDocument, c.DeliveryUncertain = false, true
	case "mapped-and-unmapped":
		// B8-02: only a mapping callback leaves an original mapped snippet uncertain, and it maps every snippet.
		for i := range side.Snippets {
			side.Snippets[i].FullDocument, side.Snippets[i].DeliveryUncertain = false, true
			c := &side.Snippets[i].Contributors[0]
			c.FullDocument, c.DeliveryUncertain = false, true
		}
		if side.Snippets[0].Mapping.Text() == "" {
			t.Fatal("fixture snippet has no mapping")
		}
		side.Snippets[1].Mapping = source.MappedText{}
	case "coverage-empty", "coverage-blank", "coverage-duplicate", "coverage-status", "coverage-unavailable",
		"coverage-without-retrieval":
		corruptCoverage(fault, side)
	case "rank-zero-tie":
		// A7-01: position two ties with rank two, so record-0 would come first.
		swapInputIDs(side)
		side.Inputs[0].Rank = 2
		side.Snippets[0].Rank = 2
	case "rank-after-zero":
		// A7-01: rank one precedes or ties every batch position, so record-0 would come first.
		swapInputIDs(side)
		side.Inputs[1].Rank = 1
		side.Snippets[1].Rank = 1
	case "complete-at-limit-remaining":
		side.Snippets = side.Snippets[:1]
		side.RenderedSnippetCount = 1
		side.Resource.Measurements = 2
		side.Resource.MaxMeasurements = 2
	default:
		t.Fatalf("unknown fault %s", fault)
	}
	return text
}

// corruptCoverage breaks one memy search admission rule (B8-03).
func corruptCoverage(fault string, side *bridge.Sidecar[uncertainty]) {
	switch fault {
	case "coverage-empty":
		side.Coverage = nil
	case "coverage-blank":
		side.Coverage = append(side.Coverage, memy.Coverage{Backend: " ", Status: "ready"})
	case "coverage-duplicate":
		side.Coverage = append(side.Coverage, side.Coverage[0])
	case "coverage-status":
		side.Coverage[0].Status = "unknown"
	case "coverage-unavailable":
		side.Coverage[0].Status = "unavailable"
	case "coverage-without-retrieval":
		side.Coverage[0].Backend = "other"
	}
}

// reseal applies a sidecar change, replaces public text when the change returns
// one, and recomputes the digest so only relational checks can reject it.
func reseal(
	t *testing.T,
	durable []byte,
	publicText string,
	mutate func(*bridge.Sidecar[uncertainty]) string,
) []byte {
	t.Helper()
	var wire map[string]json.RawMessage
	check(t, json.Unmarshal(durable, &wire))
	var extensions []map[string]json.RawMessage
	check(t, json.Unmarshal(wire["extensions"], &extensions))
	var side bridge.Sidecar[uncertainty]
	check(t, json.Unmarshal(extensions[0]["payload"], &side))
	if text := mutate(&side); text != "" {
		replacePublicText(t, wire, publicText, text)
	}
	side.Digest = ""
	raw, err := json.Marshal(side)
	check(t, err)
	digest := sha256.Sum256(raw)
	side.Digest = hex.EncodeToString(digest[:])
	extensions[0]["payload"], err = json.Marshal(side)
	check(t, err)
	wire["extensions"], err = json.Marshal(extensions)
	check(t, err)
	raw, err = json.Marshal(wire)
	check(t, err)
	return raw
}

// swapInputIDs exchanges the canonical IDs of two inputs with their references
// and snippets, leaving every association consistent.
func swapInputIDs(side *bridge.Sidecar[uncertainty]) {
	a, b := &side.Inputs[0].Reference.RecordID, &side.Inputs[1].Reference.RecordID
	*a, *b = *b, *a
	for i := range side.Inputs {
		side.References[i] = side.Inputs[i].Reference
		side.Snippets[i].DocumentID = side.Inputs[i].Reference.RecordID
	}
}
