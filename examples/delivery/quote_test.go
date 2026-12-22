package delivery

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"
	"time"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// TestQuotedAnswerWithoutModel replaces "the answer names fragment N" with a
// byte-exact check against the delivered request and the retained revision.
func TestQuotedAnswerWithoutModel(t *testing.T) {
	for _, mode := range []string{"verified", "digit", "other-fragment", "unmapped-context", "deleted-source", "number-only", "no-quote"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange: one search and one delivered request, as in TestOneSearch.
			pair := [2]string{"Тариф А & Б", "Исключение < 10 дней"}
			rs, required := fixture(t, pair)
			store := retained{}
			for _, doc := range rs.Documents() {
				store[doc.SourceMapping.Fragments()[0].Location.Reference] = doc.Content
			}
			o := options(required, false)
			if mode == "unmapped-context" {
				// An older context without exact mapping must be prepared again, not trusted.
				o.Render.Snippet = func(d retrieval.Document[metadata]) string { return d.Content }
			}
			now := time.Unix(1000, 0)
			read := scoped(t, &now, access.AuthorityFunc(func(context.Context, access.Snapshot) error { return nil }))
			delivered := deliver(t, read, rs, o, mode == "unmapped-context")
			sources, err := retainedSources(readSchema(t), store)
			check(t, err)
			if mode == "deleted-source" {
				clear(store)
			}
			answer := quotedAnswer(mode, pair)
			// Act: no model is called; the answer text is host input.
			results, err := verifyAnswer(t.Context(), read, sources, delivered, answer)
			// Assert
			assertQuotedAnswer(t, mode, results, err)
		})
	}
}

func TestParseQuotesRefusesUnrecognizedCitation(t *testing.T) {
	const valid = "«А & Б»{0:11-18}"
	for _, rest := range []string{
		"", "«ложь»", "ложь»", "«ложь", "«ложь»{1}", "ложь {1}", "ложь {1:0-8}", "\"ложь\"{1:0-8}",
		"«ложь»\u00a0{1:0-8}", "«ложь»{\u00a01:0-8}", "«ложь»{-1:0-8}", "«ложь»{№1:0-8}",
		"«ложь»{фрагмент 1}", "«ложь»{:0-8}", "«ложь»{}", "{", "}",
	} {
		t.Run(rest, func(t *testing.T) {
			// Arrange: a genuine citation shares the answer.
			answer := valid + " и " + rest
			// Act
			quotes, err := parseQuotes(answer)
			// Assert
			if rest == "" {
				if err != nil || len(quotes) != 1 || quotes[0].Text != "А & Б" {
					t.Fatalf("valid citation: %v %+v", err, quotes)
				}
				return
			}
			if !errors.Is(err, errUnverified) || len(quotes) != 0 {
				t.Fatalf("accepted %q: %v %+v", rest, err, quotes)
			}
		})
	}
}

// quotedAnswer builds host answer text in the example quote syntax.
func quotedAnswer(mode string, pair [2]string) string {
	if mode == "no-quote" {
		return "Тариф А & Б действует."
	}
	if mode == "number-only" {
		return "Тарифы описаны во фрагменте {0}."
	}
	excerpt, fragment := "А & Б", 0
	switch mode {
	case "digit":
		excerpt, fragment = "< 11", 1
	case "other-fragment":
		fragment = 1
	}
	start := strings.Index(pair[0], "А & Б")
	if excerpt == "< 11" {
		start = strings.Index(pair[1], "< 10")
	}
	return fmt.Sprintf("Тарифы описаны так: «%s»{%d:%d-%d}.", excerpt, fragment, start, start+len(excerpt))
}

func assertQuotedAnswer(t *testing.T, mode string, results []documents.QuoteResult, err error) {
	t.Helper()
	if mode == "verified" {
		if err != nil || len(results) != 1 || results[0].Original.Text() != "А & Б" ||
			results[0].Location.Reference.Revision != "r1" {
			t.Fatalf("verified answer: %v %+v", err, results)
		}
		return
	}
	if err == nil || len(results) != 0 {
		t.Fatalf("accepted %s: %+v", mode, results)
	}
	if mode != "deleted-source" && !errors.Is(err, errUnverified) {
		t.Fatalf("unexpected refusal: %v", err)
	}
}

func deliver(
	t *testing.T,
	read access.Binding,
	rs retrieval.ResultSet[metadata],
	o retrieval.DeliveryOptions[string, metadata],
	unmapped bool,
) retrieval.DeliveredText {
	t.Helper()
	if unmapped {
		o.Required = map[string][]retrieval.DeliveryPart{"page": {{
			OriginalIndex: 0,
			Span:          source.ByteSpan{End: len(rs.Documents()[0].Content)},
			Location:      rs.Documents()[0].SourceMapping.Fragments()[0].Location,
		}}}
		report, err := retrieval.CheckDelivery(t.Context(), read, rs, o)
		check(t, err)
		return report.Delivered
	}
	delivered, err := send(t.Context(), read, func(context.Context) (retrieval.ResultSet[metadata], error) {
		return rs, nil
	}, o, func(io.Reader) error { return nil })
	check(t, err)
	return delivered
}

func readSchema(t *testing.T) filter.Schema {
	t.Helper()
	fields := filter.NewSchema()
	_, err := fields.String("page")
	check(t, err)
	schema, err := fields.Build()
	check(t, err)
	return schema
}

func check(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}
