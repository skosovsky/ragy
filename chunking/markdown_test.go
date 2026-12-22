package chunking

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// sectionStarts returns the first line of every section and checks full coverage.
func sectionStarts(t *testing.T, text string) []string {
	t.Helper()
	spans, err := markdownRanges(t.Context(), text)
	if err != nil {
		t.Fatal(err)
	}
	out, end := []string{}, 0
	for _, span := range spans {
		if span.Start != end || span.End <= span.Start {
			t.Fatalf("gap or overlap at %d: %v", end, spans)
		}
		end = span.End
		line, _, _ := strings.Cut(text[span.Start:span.End], "\n")
		out = append(out, strings.TrimSuffix(line, "\r"))
	}
	if end != len(text) {
		t.Fatalf("covered %d of %d bytes", end, len(text))
	}
	return out
}

func TestMarkdownHeadingLines(t *testing.T) {
	for line, want := range map[string]bool{
		"# A": true, "## Заголовок": true, "###### A": true, "#": true, "##   ": true, "#\tA": true,
		" # A": true, "   # A": true, "# A #": true,
		"    # A": false, "\t# A": false, " \t# A": false, "#тег": false, "#5": false, "####### A": false,
		`\# A`: false, "text # A": false, "> # A": false, "- # A": false, "\u00a0# A": false, "": false,
	} {
		t.Run(line, func(t *testing.T) {
			// Arrange.
			text := "intro\n\n" + line + "\nbody\n"
			// Act.
			got := sectionStarts(t, text)
			// Assert.
			expected := []string{"intro"}
			if want {
				expected = append(expected, line)
			}
			if !slices.Equal(got, expected) {
				t.Fatalf("got %q, want %q", got, expected)
			}
		})
	}
}

func TestMarkdownCodeBlocksHideHeadings(t *testing.T) {
	for name, tc := range map[string]struct {
		text string
		want []string
	}{
		"backticks":       {"# A\n```sh\n# code\n## code\n```\n# B\n", []string{"# A", "# B"}},
		"tildes":          {"# A\n~~~\n# code\n~~~\n# B\n", []string{"# A", "# B"}},
		"first line":      {"```\n# code\n```\n# B\n", []string{"```", "# B"}},
		"indented fence":  {"# A\n   ```\n# code\n  ```\n# B\n", []string{"# A", "# B"}},
		"longer close":    {"# A\n```\n# code\n`````  \t\n# B\n", []string{"# A", "# B"}},
		"unclosed":        {"# A\n```\n# code\n\n# code\n", []string{"# A"}},
		"unclosed tildes": {"# A\n~~~ sh\n# code", []string{"# A"}},
		"shorter close":   {"# A\n````\n# code\n```\n# code\n````\n# B\n", []string{"# A", "# B"}},
		"other marker":    {"# A\n~~~\n```\n# code\n~~~\n# B\n", []string{"# A", "# B"}},
		"close with text": {"# A\n```\n# code\n``` sh\n# code\n```\n# B\n", []string{"# A", "# B"}},
		"deep close":      {"# A\n```\n# code\n    ```\n# code\n```\n# B\n", []string{"# A", "# B"}},
		"deep open":       {"# A\n    ```\n# B\n", []string{"# A", "# B"}},
		"two markers":     {"# A\n``\n# B\n", []string{"# A", "# B"}},
		"inline code":     {"# A\n``` `a` ```\n# B\n", []string{"# A", "# B"}},
		"tilde info":      {"# A\n~~~ `a`\n# code\n~~~\n# B\n", []string{"# A", "# B"}},
		// Unsupported constructs neither hide a heading line nor create a section.
		"setext":       {"A\n===\n\nB\n---\n", []string{"A"}},
		"html":         {"<pre>\n# A\n</pre>\n<h1>B</h1>\n", []string{"<pre>", "# A"}},
		"front matter": {"---\n# comment\ntitle: A\n---\n# B\n", []string{"---", "# comment", "# B"}},
		"quoted code":  {"> ```\n# A\n> ```\n# B\n", []string{"> ```", "# A", "# B"}},
		// The opening line in a list is not seen, so the closing line opens a block.
		"code in list": {"- ```\n  # A\n  ```\n# B\n", []string{"- ```", "  # A"}},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			got := sectionStarts(t, tc.text)
			// Assert.
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
			// The line ending does not change a boundary.
			windows := sectionStarts(t, strings.ReplaceAll(tc.text, "\n", "\r\n"))
			if !slices.Equal(windows, tc.want) {
				t.Fatalf("CRLF: got %q, want %q", windows, tc.want)
			}
		})
	}
}

func TestMarkdownAcceptsLoneCarriageReturn(t *testing.T) {
	// Arrange.
	const text = "# A\rbody\r```\r# code\r```\r# B"
	// Act.
	spans, err := markdownRanges(t.Context(), text)
	// Assert.
	if err != nil || len(spans) != 2 || text[spans[1].Start:] != "# B" {
		t.Fatalf("%v %v", spans, err)
	}
}

const mixedMarkdown = "  \r\n# Прокат  \r\n\r\nТекст «А & Б».\r\n\r\n```sh\r\n# Открыть смену\r\nrun\r\n```\r\n\r\n   ## Залог\r\nЗалог 3000 ₽.\r\n#тег\r\n"

func markdownSplitter(t *testing.T, size int) *Markdown[struct{}] {
	t.Helper()
	base, err := NewRecursive[struct{}](size, 0, []string{"\n\n", "\n", " "})
	if err != nil {
		t.Fatal(err)
	}
	splitter, err := NewMarkdown(base)
	if err != nil {
		t.Fatal(err)
	}
	return splitter
}

func markdownDocument(t *testing.T, text string) retrieval.Document[struct{}] {
	t.Helper()
	location := source.Locator{
		Reference: source.Reference{
			Namespace: "n", Source: "s", Revision: "r1", Transformation: "sections-v2",
			AccessFingerprint: "public", Artifact: "doc", Representation: "markdown",
		},
		Kind: source.TextLocation,
		Span: source.ByteSpan{Start: 0, End: len(text)},
	}
	mapping, err := source.OriginalText(location, text)
	if err != nil {
		t.Fatal(err)
	}
	return retrieval.Document[struct{}]{ID: "doc", Content: text, SourceMapping: mapping}
}

// Code that looks like a heading stays in its section, and every projected chunk
// still addresses its exact original bytes.
func TestMarkdownSplitKeepsExactBytesAfterProjection(t *testing.T) {
	for name, tc := range map[string]struct {
		size int
		want []string
	}{
		"whole-sections": {500, []string{
			"# Прокат  \r\n\r\nТекст «А & Б».\r\n\r\n```sh\r\n# Открыть смену\r\nrun\r\n```",
			"## Залог\r\nЗалог 3000 ₽.\r\n#тег",
		}},
		"small-chunks": {12, nil},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			doc := markdownDocument(t, mixedMarkdown)
			// Act.
			chunks, err := markdownSplitter(t, tc.size).Split(t.Context(), doc)
			if err != nil {
				t.Fatal(err)
			}
			projected, err := ProjectDocuments(chunks, ProjectionConfig[struct{}, struct{}, struct{}]{
				Source:    SourceDescriptor[struct{}]{ID: "doc"},
				IndexText: OriginalIndexText[struct{}],
				MetadataProjector: MetadataProjectorFunc[struct{}, struct{}, struct{}](
					func(SourceDescriptor[struct{}], Chunk[struct{}], ChunkIdentity) (struct{}, error) {
						return struct{}{}, nil
					},
				),
			})
			// Assert.
			if err != nil || len(projected) != len(chunks) {
				t.Fatal(err)
			}
			texts := []string{}
			for i, p := range projected {
				texts = append(texts, p.Content)
				at := p.SourceMapping.Fragments()[0].Location.Span
				if at != chunks[i].InputSpan || mixedMarkdown[at.Start:at.End] != p.Content {
					t.Fatalf("chunk %d: %v %v %q", i, at, chunks[i].InputSpan, p.Content)
				}
			}
			if tc.want != nil && !slices.Equal(texts, tc.want) {
				t.Fatalf("got %q", texts)
			}
		})
	}
}

func TestMarkdownSplitReturnsNothingOnFailure(t *testing.T) {
	// Arrange.
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	foreign := markdownDocument(t, mixedMarkdown)
	foreign.Content = "# другой текст"
	for name, tc := range map[string]struct {
		ctx  context.Context
		doc  retrieval.Document[struct{}]
		want error
	}{
		"canceled":     {canceled, markdownDocument(t, mixedMarkdown), context.Canceled},
		"invalid-utf8": {t.Context(), retrieval.Document[struct{}]{ID: "doc", Content: "# A\n\xff"}, ragy.ErrInvalidArgument},
		"wrong-span":   {t.Context(), foreign, nil},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			chunks, err := markdownSplitter(t, 500).Split(tc.ctx, tc.doc)
			// Assert.
			if err == nil || chunks != nil || (tc.want != nil && !errors.Is(err, tc.want)) {
				t.Fatalf("%v %v", chunks, err)
			}
		})
	}
}

// The scan stops at the check that observes the cancellation.
func TestMarkdownRangesStopWhenCanceledDuringScan(t *testing.T) {
	text := strings.Repeat("# A\n```\n# code\n```\n", 4)
	total := &countingContext{Context: t.Context(), limit: 1 << 30}
	if _, err := markdownRanges(total, text); err != nil {
		t.Fatal(err)
	}
	for limit := range total.calls {
		// Arrange.
		ctx := &countingContext{Context: t.Context(), limit: limit}
		// Act.
		spans, err := markdownRanges(ctx, text)
		// Assert.
		if !errors.Is(err, context.Canceled) || spans != nil {
			t.Fatalf("after %d checks: %v %v", limit, spans, err)
		}
	}
}

// countingContext reports cancellation after limit successful checks.
type countingContext struct {
	context.Context

	calls, limit int
}

func (c *countingContext) Err() error {
	if c.calls >= c.limit {
		return context.Canceled
	}
	c.calls++
	return nil
}
