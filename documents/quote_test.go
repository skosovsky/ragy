package documents_test

import (
	"context"
	"errors"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// Retained r1 text: two delivered fragments address different byte ranges.
const quoteSource = "Цена 150 ₽ & скидка. Срок 30 дней."

type quoteFixture struct {
	hydrationFixture

	delivered retrieval.DeliveredText
	first     source.Locator
	second    source.Locator
}

func newQuoteFixture(t *testing.T) quoteFixture {
	t.Helper()
	f := quoteFixture{hydrationFixture: newHydrationFixture(t)}
	f.host.payloads[f.r1] = retrieval.Document[payloadMeta]{ID: f.r1.Artifact, Content: quoteSource}
	f.host.payloads[f.r2] = retrieval.Document[payloadMeta]{ID: f.r2.Artifact, Content: "Цена 990 ₽ в новой редакции."}
	split := len("Цена 150 ₽ & скидка.")
	f.first = source.Locator{Reference: f.r1, Kind: source.TextLocation, Span: source.ByteSpan{End: split}}
	f.second = source.Locator{
		Reference: f.r1,
		Kind:      source.TextLocation,
		Span:      source.ByteSpan{Start: split + 1, End: len(quoteSource)},
	}
	f.delivered = deliveredText(t, original(t, f.first), original(t, f.second))
	return f
}

func original(t *testing.T, location source.Locator) source.MappedText {
	t.Helper()
	mapped, err := source.OriginalText(location, quoteSource)
	if err != nil {
		t.Fatal(err)
	}
	return mapped
}

// deliveredText imitates a decoded projection: labels and separators surround each element.
func deliveredText(t *testing.T, parts ...source.MappedText) retrieval.DeliveredText {
	t.Helper()
	text := "[untrusted]\n"
	var out retrieval.DeliveredText
	for i, part := range parts {
		text += "<part index=\"x\">"
		start := len(text)
		text += part.Text()
		out.Elements = append(out.Elements, retrieval.DeliveredElement{
			SnippetIndex: i,
			Span:         source.ByteSpan{Start: start, End: len(text)},
			Mapping:      part,
		})
		text += "</part>\n"
	}
	out.Text = text
	return out
}

func quote(fragment int, content, excerpt string) documents.Quote {
	start := strings.Index(content, excerpt)
	return documents.Quote{
		Fragment: fragment,
		Span:     source.ByteSpan{Start: start, End: start + len(excerpt)},
		Text:     excerpt,
	}
}

func (f quoteFixture) verify(ctx context.Context, quotes ...documents.Quote) (documents.QuoteReport, error) {
	return f.reader.VerifyQuotes(ctx, documents.QuoteRequest{Read: f.read, Delivered: f.delivered, Quotes: quotes})
}

func verified(report documents.QuoteReport) int {
	n := 0
	for _, result := range report.Results {
		if result.Verified {
			n++
		}
	}
	return n
}

func TestQuoteVerificationResolvesDeliveredRetainedRevision(t *testing.T) {
	// Arrange: two quotes in two fragments of one retained revision; r2 is newer.
	f := newQuoteFixture(t)
	first := f.first.Span
	price := quote(0, quoteSource[first.Start:first.End], "150 ₽ & скидка")
	term := quote(1, quoteSource[f.second.Span.Start:f.second.Span.End], "30 дней")
	// Act
	report, err := f.verify(t.Context(), price, term)
	// Assert: exact r1 coordinates, original bytes, one batch load.
	if err != nil || len(report.Results) != 2 || verified(report) != 2 {
		t.Fatalf("verification: %v %+v", err, report)
	}
	got := report.Results[0]
	want := f.first
	want.Span = source.ByteSpan{Start: price.Span.Start, End: price.Span.End}
	if got.Location != want || got.Original.Text() != price.Text || got.Location.Reference.Revision != "r1" {
		t.Fatalf("location %+v original %q", got.Location, got.Original.Text())
	}
	if f.host.loadCalls != 1 || len(f.host.loaded) != 1 || f.host.loaded[0] != f.r1 {
		t.Fatalf("source read %d times: %v", f.host.loadCalls, f.host.loaded)
	}
}

func TestQuoteVerificationZeroConfirmations(t *testing.T) {
	for _, fault := range []string{
		"digit", "other-fragment", "undelivered", "rune-break", "repeated-fragment", "mixed-revisions",
		"derived", "unobserved", "substituted-original", "outside-fragment", "uncertain", "ocr-image", "cell",
		"forged-projection",
	} {
		t.Run(fault, func(t *testing.T) {
			// Arrange
			f := newQuoteFixture(t)
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			q := quote(0, content, "150 ₽")
			switch fault {
			case "digit":
				q.Text = "151 ₽"
			case "other-fragment":
				q.Fragment = 1
			case "undelivered":
				f.delivered.Elements = f.delivered.Elements[1:]
			case "rune-break":
				// The range ends inside the ruble sign; valid text of that length cannot match it.
				q.Span.End--
				q.Text = "150 ab"
			case "repeated-fragment":
				f.delivered.Elements = append(f.delivered.Elements, f.delivered.Elements[0])
			case "mixed-revisions":
				newer, err := source.OriginalText(
					source.Locator{
						Reference: f.r2,
						Kind:      source.TextLocation,
						Span:      source.ByteSpan{End: len("Цена ")},
					},
					"Цена 990 ₽ в новой редакции.",
				)
				check(t, err)
				joined, err := source.JoinMapped("", original(t, f.first), newer)
				check(t, err)
				f.delivered = deliveredText(t, joined)
				q = documents.Quote{
					Fragment: 0,
					Span:     source.ByteSpan{Start: len(content) - 3, End: len(content) + 2},
					Text:     joined.Text()[len(content)-3 : len(content)+2],
				}
			case "derived":
				derived, err := source.DerivedText(content, []source.Locator{f.first})
				check(t, err)
				f.delivered = deliveredText(t, derived)
			case "ocr-image", "cell":
				// Region text and logical cells retain supports without an exact byte interval.
				page := source.PageGeometry{PhysicalIndex: 0, Width: 600, Height: 800}
				support := source.Locator{
					Reference: f.r1, Kind: source.ImageLocation, Page: page,
					Region: source.Rectangle{Left: 10, Top: 10, Right: 200, Bottom: 40},
				}
				if fault == "cell" {
					support = source.Locator{
						Reference: f.r1, Kind: source.CellLocation, Page: page,
						Cell: source.TableCell{Table: "t1", Element: "c1", RowSpan: 1, ColumnSpan: 1},
					}
				}
				mapped, err := source.SupportedOriginalText(content, []source.Locator{support})
				check(t, err)
				f.delivered = deliveredText(t, mapped)
			case "unobserved":
				f.delivered.Elements[0].Mapping = source.MappedText{}
			case "substituted-original":
				f.host.payloads[f.r1] = retrieval.Document[payloadMeta]{
					ID:      f.r1.Artifact,
					Content: "Цена 990 ₽ & скидка. Срок 30 дней.",
				}
			case "outside-fragment":
				q.Span = source.ByteSpan{Start: len(content) - 1, End: len(content) + 3}
				q.Text = f.delivered.Text[f.delivered.Elements[0].Span.End-1 : f.delivered.Elements[0].Span.End+3]
			case "uncertain":
				f.delivered.Elements = nil
			case "forged-projection":
				// The request carried 151 while the mapping still describes the original 150.
				f.delivered.Text = strings.Replace(f.delivered.Text, "150 ₽", "151 ₽", 1)
			}
			// Act
			report, err := f.verify(t.Context(), q)
			// Assert
			if err != nil || len(report.Results) != 1 || verified(report) != 0 ||
				report.Results[0].Original.Text() != "" || report.Results[0].Location != (source.Locator{}) {
				t.Fatalf("confirmed fault: %v %+v", err, report)
			}
			// Only a quote that matches the request reaches the source.
			if fault != "substituted-original" && (f.host.describeCalls != 0 || f.host.loadCalls != 0) {
				t.Fatalf("unmatched quote reached source: %d %d", f.host.describeCalls, f.host.loadCalls)
			}
		})
	}
}

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestQuoteVerificationRejectsInvalidRangeBeforeLoad(t *testing.T) {
	for name, q := range map[string]documents.Quote{
		"empty":    {Fragment: 0, Span: source.ByteSpan{Start: 3, End: 3}, Text: ""},
		"reversed": {Fragment: 0, Span: source.ByteSpan{Start: 4, End: 2}, Text: "ab"},
		"negative": {Fragment: 0, Span: source.ByteSpan{Start: -1, End: 2}, Text: "abc"},
		"length":   {Fragment: 0, Span: source.ByteSpan{Start: 0, End: 4}, Text: "Цена"},
		"encoding": {Fragment: 0, Span: source.ByteSpan{Start: 0, End: 1}, Text: "\xd0"},
		"fragment": {Fragment: -1, Span: source.ByteSpan{Start: 0, End: 2}, Text: "Ц"},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange: a valid quote shares the batch.
			f := newQuoteFixture(t)
			valid := quote(0, quoteSource[:f.first.Span.End], "Цена")
			// Act
			report, err := f.verify(t.Context(), valid, q)
			// Assert
			if !errors.Is(err, ragy.ErrInvalidArgument) || len(report.Results) != 0 ||
				f.host.describeCalls != 0 || f.host.loadCalls != 0 {
				t.Fatalf(
					"invalid range reached source: %v describe=%d load=%d",
					err,
					f.host.describeCalls,
					f.host.loadCalls,
				)
			}
		})
	}
}

func TestQuoteVerificationFailsClosed(t *testing.T) {
	for _, mode := range []string{"one-denied", "revoked-last", "canceled-last", "expired-last", "deleted"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange: one quote per revision so a single denial covers the whole batch.
			f := newQuoteFixture(t)
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			quotes := []documents.Quote{quote(0, content, "150 ₽")}
			switch mode {
			case "one-denied":
				r3 := f.r1
				r3.Artifact = "c3"
				f.host.descriptors[r3] = permissionMeta{tenant: "foreign", visibility: "public"}
				f.host.payloads[r3] = retrieval.Document[payloadMeta]{ID: "c3", Content: "Закрытый текст"}
				closed := source.Locator{
					Reference: r3,
					Kind:      source.TextLocation,
					Span:      source.ByteSpan{End: len("Закрытый")},
				}
				mapped, err := source.OriginalText(closed, "Закрытый текст")
				check(t, err)
				f.delivered = deliveredText(t, original(t, f.first), mapped)
				quotes = append(
					quotes,
					documents.Quote{Fragment: 1, Span: source.ByteSpan{End: len("Закрытый")}, Text: "Закрытый"},
				)
			case "revoked-last":
				f.host.afterLoad = func() { *f.revoked = true }
			case "canceled-last":
				f.host.afterLoad = cancel
			case "expired-last":
				// The first check after the last callback observes now == ExpiresAt.
				loaded := false
				f.host.afterLoad = func() { loaded = true }
				*f.onValidate = func(now *time.Time) {
					if loaded {
						*now = now.Add(10 * time.Second)
					}
				}
			case "deleted":
				delete(f.host.descriptors, f.r1)
			}
			// Act
			report, err := f.verify(ctx, quotes...)
			// Assert: no text, locations or partial subset.
			if err == nil || len(report.Results) != 0 {
				t.Fatalf("partial quote report: %v %+v", err, report)
			}
			if (mode == "one-denied" || mode == "deleted") && f.host.loadCalls != 0 {
				t.Fatalf("denied batch loaded %d times", f.host.loadCalls)
			}
		})
	}
}

// TestQuoteVerificationReportsBrokenRetainedText separates a damaged store from a malformed quote.
func TestQuoteVerificationReportsBrokenRetainedText(t *testing.T) {
	for name, retained := range map[string]string{
		"shorter":    "Цена",
		"split-rune": strings.Replace(quoteSource, "Цена 150", "Цена 1505", 1),
		"encoding":   quoteSource + "\xff",
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange: the retained r1 no longer holds the delivered range at rune boundaries.
			f := newQuoteFixture(t)
			f.host.payloads[f.r1] = retrieval.Document[payloadMeta]{ID: f.r1.Artifact, Content: retained}
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			// Act
			report, err := f.verify(t.Context(), quote(0, content, "150 ₽"))
			// Assert
			if !errors.Is(err, ragy.ErrProtocol) || errors.Is(err, ragy.ErrInvalidArgument) ||
				len(report.Results) != 0 || f.host.loadCalls != 1 {
				t.Fatalf("retained text: %v %+v loads=%d", err, report, f.host.loadCalls)
			}
		})
	}
}

// verifyDamagedAt damages the store and closes the read on access check number at; 0 keeps it open.
func verifyDamagedAt(t *testing.T, mode string, at int) (int, documents.QuoteReport, error) {
	t.Helper()
	f := newQuoteFixture(t)
	f.host.payloads[f.r1] = retrieval.Document[payloadMeta]{ID: f.r1.Artifact, Content: "Цена"}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	checks := 0
	*f.onValidate = func(now *time.Time) {
		checks++
		if mode == "denied-once" {
			// The authority recovers on the next check.
			*f.revoked = checks == at
		}
		if checks != at {
			return
		}
		switch mode {
		case "revoked":
			*f.revoked = true
		case "expired":
			*now = now.Add(10 * time.Second)
		case "canceled":
			cancel()
		}
	}
	content := quoteSource[f.first.Span.Start:f.first.Span.End]
	report, err := f.verify(ctx, quote(0, content, "150 ₽"))
	return checks, report, err
}

func TestQuoteVerificationHidesResolveClassAtEveryGate(t *testing.T) {
	for mode, cause := range map[string]error{
		"revoked":     ragy.ErrUnavailable,
		"denied-once": ragy.ErrUnavailable,
		"expired":     ragy.ErrUnavailable,
		"canceled":    context.Canceled,
	} {
		t.Run(mode, func(t *testing.T) {
			// Arrange: count the access checks of an undisturbed call.
			total, _, err := verifyDamagedAt(t, mode, 0)
			if total == 0 || !errors.Is(err, ragy.ErrProtocol) || errors.Is(err, cause) {
				t.Fatalf("undisturbed call: checks=%d %v", total, err)
			}
			for at := 1; at <= total; at++ {
				// Act
				_, report, err := verifyDamagedAt(t, mode, at)
				// Assert: the access cause stays visible and never looks like a malformed quote.
				if !errors.Is(err, cause) || errors.Is(err, ragy.ErrInvalidArgument) ||
					len(report.Results) != 0 {
					t.Fatalf("check %d of %d: %v %+v", at, total, err, report)
				}
			}
		})
	}
}

// TestQuoteVerificationGatesDamagedResult proves that a failed resolution still passes the final gate.
func TestQuoteVerificationGatesDamagedResult(t *testing.T) {
	// Arrange: count the checks ResolveText makes on the same damaged store.
	f := newQuoteFixture(t)
	f.host.payloads[f.r1] = retrieval.Document[payloadMeta]{ID: f.r1.Artifact, Content: "Цена"}
	inside := 0
	*f.onValidate = func(*time.Time) { inside++ }
	_, err := f.reader.ResolveText(t.Context(), documents.TextResolveRequest{
		Read: f.read, Locations: []source.Locator{f.first},
	})
	if !errors.Is(err, ragy.ErrInvalidArgument) {
		t.Fatal(err)
	}
	// Act
	total, _, err := verifyDamagedAt(t, "open", 0)
	// Assert: one check before the resolver and one after it.
	if !errors.Is(err, ragy.ErrProtocol) || total != inside+2 {
		t.Fatalf("checks %d, resolver %d: %v", total, inside, err)
	}
}

func TestQuoteVerificationKeepsHostErrorClass(t *testing.T) {
	for _, callback := range []string{"catalog", "loader"} {
		t.Run(callback, func(t *testing.T) {
			// Arrange
			f := newQuoteFixture(t)
			cause := errors.New("storage offline")
			if callback == "catalog" {
				f.host.describeErr = cause
			} else {
				f.host.loadErr = cause
			}
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			// Act
			report, err := f.verify(t.Context(), quote(0, content, "150 ₽"))
			// Assert: a host failure is not reported as a damaged original.
			if !errors.Is(err, cause) || errors.Is(err, ragy.ErrProtocol) || len(report.Results) != 0 {
				t.Fatalf("host failure: %v %+v", err, report)
			}
		})
	}
}

// TestQuoteVerificationGatesUnmatchedBatch covers the only final gate of a batch that never reaches the source.
func TestQuoteVerificationGatesUnmatchedBatch(t *testing.T) {
	// Arrange: the read is revoked right after the entry check.
	f := newQuoteFixture(t)
	checks := 0
	*f.onValidate = func(*time.Time) {
		checks++
		*f.revoked = checks > 1
	}
	content := quoteSource[f.first.Span.Start:f.first.Span.End]
	unmatched := quote(0, content, "150 ₽")
	unmatched.Text = "151 ₽"
	// Act
	report, err := f.verify(t.Context(), unmatched)
	// Assert
	if err == nil || len(report.Results) != 0 || f.host.describeCalls != 0 || checks != 2 {
		t.Fatalf("revoked read reported: %v %+v checks=%d", err, report, checks)
	}
}

func TestQuoteVerificationBoundsBatch(t *testing.T) {
	for _, n := range []int{1024, 1025} {
		t.Run(strconv.Itoa(n), func(t *testing.T) {
			// Arrange
			f := newQuoteFixture(t)
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			quotes := slices.Repeat([]documents.Quote{quote(0, content, "150 ₽")}, n)
			// Act
			report, err := f.verify(t.Context(), quotes...)
			// Assert: one source is read once for the whole batch.
			if n == 1024 {
				if err != nil || verified(report) != n || f.host.loadCalls != 1 {
					t.Fatalf("full batch: %v verified=%d loads=%d", err, verified(report), f.host.loadCalls)
				}
				return
			}
			if !errors.Is(err, ragy.ErrInvalidArgument) || f.host.describeCalls != 0 {
				t.Fatalf("oversized batch: %v", err)
			}
		})
	}
}

func TestQuoteVerificationKeepsRequestFilters(t *testing.T) {
	for _, value := range []string{"public", "internal"} {
		t.Run(value, func(t *testing.T) {
			// Arrange: the search filter of the same request narrows the binding.
			f := newQuoteFixture(t)
			builder, err := filter.NewBuilder(f.schema)
			check(t, err)
			visibility, err := f.schema.StringField("visibility")
			check(t, err)
			filters, err := filter.Eq(builder, visibility, value).Build()
			check(t, err)
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			// Act
			report, err := f.reader.VerifyQuotes(t.Context(), documents.QuoteRequest{
				Read: f.read, Filters: filters, Delivered: f.delivered,
				Quotes: []documents.Quote{quote(0, content, "150 ₽")},
			})
			// Assert
			if value == "public" {
				if err != nil || verified(report) != 1 {
					t.Fatalf("matching filter: %v %+v", err, report)
				}
				return
			}
			if err == nil || len(report.Results) != 0 || f.host.loadCalls != 0 {
				t.Fatalf("filtered source resolved: %v loads=%d", err, f.host.loadCalls)
			}
		})
	}
}

func TestVerbatimQuoteDoesNotProveClaim(t *testing.T) {
	// Arrange: a host answer pairs a false claim with a genuine verbatim excerpt.
	f := newQuoteFixture(t)
	content := quoteSource[f.first.Span.Start:f.first.Span.End]
	excerpt := quote(0, content, "Цена 150 ₽")
	claim := documents.Quote{Fragment: 0, Span: excerpt.Span, Text: "Цена 200 ₽"}
	// Act
	report, err := f.verify(t.Context(), excerpt, claim)
	// Assert: only the excerpt bytes are confirmed; the claim text has no confirmation.
	if err != nil || !report.Results[0].Verified || report.Results[1].Verified ||
		report.Results[0].Original.Text() != excerpt.Text {
		t.Fatalf("claim confirmed: %v %+v", err, report)
	}
}

func TestQuoteLookupContractIsIndependent(t *testing.T) {
	// Arrange: the standalone Reader.Lookup path over the same retained identity.
	f := newQuoteFixture(t)
	// Act
	payloads, err := f.reader.Lookup(t.Context(), f.request())
	// Assert: whole retained r1 payload, never r2, one admitted load.
	if err != nil || len(payloads) != 1 || payloads[0].Reference != f.r1 ||
		payloads[0].Payload.Content != quoteSource || f.host.loadCalls != 1 {
		t.Fatalf("lookup: %v %+v", err, payloads)
	}
}

func TestQuoteVerificationUsesPinnedPublication(t *testing.T) {
	for _, pinned := range []string{"r1", "r2"} {
		t.Run(pinned, func(t *testing.T) {
			// Arrange: the request binding pins one revision of the same source.
			f := newQuoteFixture(t)
			ref := f.r1
			ref.Revision = pinned
			publication, err := access.PinPublication("quote-pin", []access.TargetRevision{{
				Target: "lexical", Namespace: ref.Namespace, Source: ref.Source, Revision: ref.Revision,
				Transformation: ref.Transformation, AccessFingerprint: ref.AccessFingerprint,
			}})
			check(t, err)
			builder, err := filter.NewBuilder(f.schema)
			check(t, err)
			tenant, err := f.schema.StringField("tenant")
			check(t, err)
			mandatory, err := filter.Eq(builder, tenant, "a").Build()
			check(t, err)
			now := time.Unix(100, 0)
			f.read, err = access.Scoped(access.ScopedConfig{
				Snapshot: access.Snapshot{
					Identity:    "policy",
					PolicyEpoch: 7,
					IssuedAt:    now,
					ExpiresAt:   now.Add(time.Minute),
				},
				Mandatory:   mandatory,
				Schema:      f.schema,
				Publication: publication,
				Now:         func() time.Time { return now },
				Authority:   access.AuthorityFunc(func(context.Context, access.Snapshot) error { return nil }),
			})
			check(t, err)
			content := quoteSource[f.first.Span.Start:f.first.Span.End]
			// Act
			report, err := f.verify(t.Context(), quote(0, content, "150 ₽"))
			// Assert: r1 resolves only inside a publication that contains r1.
			if pinned == "r1" {
				if err != nil || verified(report) != 1 || report.Results[0].Location.Reference != f.r1 {
					t.Fatalf("pinned r1: %v %+v", err, report)
				}
				return
			}
			if err == nil || len(report.Results) != 0 || f.host.loadCalls != 0 {
				t.Fatalf("unpublished r1 resolved: %v loads=%d", err, f.host.loadCalls)
			}
		})
	}
}
