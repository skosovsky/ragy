//go:build integration

package pdf_test

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	pdfadapter "github.com/skosovsky/ragy/adapters/pdf"
	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/source"
)

func TestIntegrationPDFLayoutParser(t *testing.T) {
	// Arrange.
	parser, err := pdfadapter.New(parserConfig(integrationPython(t)))
	if err != nil {
		t.Fatal(err)
	}
	input := layout.Input{Reference: fixtureReference(), Data: loadFixture(t)}
	// Act.
	document, err := parser.Parse(context.Background(), input)
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	if document.PageCount != 2 || len(document.Pages) != 2 || document.Coverage != layout.Partial {
		t.Fatalf("coverage/page count %+v", document)
	}
	first, second := document.Pages[0], document.Pages[1]
	if first.Text != "Alpha beta. Gamma. Revenue 2023 2024" || first.Geometry.PrintedLabel != "i" ||
		second.Geometry.PrintedLabel != "1" {
		t.Fatal("normalized representation or labels changed")
	}
	if first.Geometry.PhysicalIndex != 0 || second.Geometry.PhysicalIndex != 1 || second.Geometry.Rotation != 90 ||
		second.Geometry.Width != 600 ||
		second.Geometry.Height != 800 {
		t.Fatal("physical page geometry changed")
	}
	if first.Words[1].Span != (source.ByteSpan{Start: 6, End: 11}) || first.Text[6:10] != "beta" {
		t.Fatal("UTF-8 offsets address a different representation")
	}
	if len(first.Cells) != 3 || first.Cells[0].Text != "Revenue" || first.Cells[0].Location.Cell.ColumnSpan != 2 {
		t.Fatalf("merged cell duplicated/lost %+v", first.Cells)
	}
	region := source.Rectangle{Left: 100, Top: 200, Right: 300, Bottom: 400}
	if len(first.Images) != 1 || len(second.Images) != 1 || first.Images[0].Location.Region != region ||
		second.Images[0].Location.Region != region {
		t.Fatal("native rotated rectangles not normalized to original coordinates")
	}
	if second.Coverage != layout.Partial || second.Text != "" || second.Diagnostics[0].Code != "ocr_unprocessed" {
		t.Fatal("missing OCR fabricated successful content")
	}
	for _, page := range document.Pages {
		if page.Reference.Revision != "r1" || page.Reference.Transformation != input.Reference.Transformation ||
			page.Reference.Representation != "normalized-page-text" {
			t.Fatal("source identity lost")
		}
	}
}

func TestIntegrationPDFParserPageLimitPreservesPartialCoverage(t *testing.T) {
	// Arrange.
	config := parserConfig(integrationPython(t))
	config.Limits.Pages = 1
	parser, err := pdfadapter.New(config)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	document, err := parser.Parse(
		context.Background(),
		layout.Input{Reference: fixtureReference(), Data: loadFixture(t)},
	)
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	if document.PageCount != 2 || len(document.Pages) != 1 || document.Coverage != layout.Partial ||
		document.Diagnostics[0].Code != "page_limit" {
		t.Fatal("limited parse promoted to complete document")
	}
}

func TestIntegrationPDFParserRejectsBadPDFAndElementLimits(t *testing.T) {
	python := integrationPython(t)
	for _, tc := range []struct {
		name   string
		change func(*pdfadapter.Config, *[]byte)
		want   error
	}{
		{"invalid PDF", func(_ *pdfadapter.Config, d *[]byte) { *d = []byte("private-source-sentinel") }, ragy.ErrInvalidArgument},
		{"damaged page content", func(_ *pdfadapter.Config, d *[]byte) {
			*d = ascii85PDF(damagedASCII85, nil)
		}, ragy.ErrInvalidArgument},
		{"input limit", func(c *pdfadapter.Config, _ *[]byte) { c.Limits.InputBytes = 1 }, ragy.ErrInvalidArgument},
		{"word limit", func(c *pdfadapter.Config, _ *[]byte) { c.Limits.Words = 1 }, ragy.ErrInvalidArgument},
		{"cell limit", func(c *pdfadapter.Config, _ *[]byte) { c.Limits.Cells = 1 }, ragy.ErrInvalidArgument},
		{"image limit", func(c *pdfadapter.Config, d *[]byte) {
			c.Limits.Images = 1
			*d = ascii85PDF(twoImages, nil)
		}, ragy.ErrInvalidArgument},
		{"output limit", func(c *pdfadapter.Config, _ *[]byte) { c.Limits.OutputBytes = 1 }, ragy.ErrInvalidArgument},
		{"dependency limit", func(_ *pdfadapter.Config, d *[]byte) {
			*d = ascii85PDF(ascii85Page, ascii85Bomb)
		}, ragy.ErrInvalidArgument},
		{"engine failure", func(c *pdfadapter.Config, _ *[]byte) { c.Python = "/usr/bin/false" }, ragy.ErrUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			config, data := parserConfig(python), loadFixture(t)
			config.Limits.Timeout = 30 * time.Second
			tc.change(&config, &data)
			parser, err := pdfadapter.New(config)
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			document, err := parser.Parse(context.Background(), layout.Input{Reference: fixtureReference(), Data: data})
			// Assert.
			if !errors.Is(err, tc.want) || len(document.Pages) != 0 || document.Reference.Source != "" {
				t.Fatalf("class %v, want %v; pages %d", err, tc.want, len(document.Pages))
			}
			for _, private := range []string{"private-source-sentinel", "Alpha", "Limit reached", "Traceback"} {
				if strings.Contains(err.Error(), private) {
					t.Fatalf("error text contains %q", private)
				}
			}
		})
	}
}

// Page content has no expansion limit in the engine, so only the deadline and
// cancellation stop it. Peak memory stays a matter of host process isolation.
func TestIntegrationPDFParserStopsExpandingContent(t *testing.T) {
	python := integrationPython(t)
	for _, tc := range []struct {
		name string
		want error
	}{{"valid", nil}, {"deadline", context.DeadlineExceeded}, {"cancelled", context.Canceled}} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			config := parserConfig(python)
			config.Limits.Timeout = 30 * time.Second
			content := ascii85Bomb
			switch tc.name {
			case "valid":
				content = ascii85Page
			case "deadline":
				config.Limits.Timeout = time.Second
			case "cancelled":
				time.AfterFunc(time.Second, cancel)
			}
			parser, err := pdfadapter.New(config)
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			document, err := parser.Parse(ctx, layout.Input{
				Reference: fixtureReference(), Data: ascii85PDF(content, nil),
			})
			// Assert.
			if tc.want == nil {
				if err != nil || len(document.Pages) != 1 || document.Pages[0].Text != "Alpha" {
					t.Fatalf("valid ASCII85 rejected: %v", err)
				}
				return
			}
			if !errors.Is(err, tc.want) || err.Error() != tc.want.Error() || len(document.Pages) != 0 {
				t.Fatalf("stopped parse: %v, pages %d", err, len(document.Pages))
			}
		})
	}
}

// The retained layout fixtures let a host start from parsed data without Python.
func TestIntegrationPDFStatementMatchesRetainedLayout(t *testing.T) {
	for _, revision := range []string{"r2", "r3"} {
		t.Run(revision, func(t *testing.T) {
			// Arrange.
			encoded, err := os.ReadFile("testdata/statement-" + revision + ".json")
			if err != nil {
				t.Fatal(err)
			}
			var want layout.Document
			if err = json.Unmarshal(encoded, &want); err != nil {
				t.Fatal(err)
			}
			// Act.
			actual := parseStatement(t, revision, want.Reference)
			// Assert.
			if actual != strings.TrimSpace(string(encoded)) {
				t.Fatalf("engine output differs from the retained layout:\n%s", actual)
			}
		})
	}
}

func parseStatement(t *testing.T, revision string, ref source.Reference) string {
	t.Helper()
	data, err := os.ReadFile("testdata/statement-" + revision + ".pdf")
	if err != nil {
		t.Fatal(err)
	}
	config := parserConfig(integrationPython(t))
	config.Transformation = ref.Transformation
	parser, err := pdfadapter.New(config)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := parser.Parse(t.Context(), layout.Input{Reference: ref, Data: data})
	if err != nil {
		t.Fatal(err)
	}
	actual, err := json.Marshal(parsed)
	if err != nil {
		t.Fatal(err)
	}
	return string(actual)
}

func TestIntegrationPDFParserRejectsUnsupportedNativeGeometry(t *testing.T) {
	python := integrationPython(t)
	for _, kind := range []string{"crop", "rotation", "rotated table"} {
		t.Run(kind, func(t *testing.T) {
			// Arrange: real PDF bytes whose native geometry is outside this declared profile.
			script := `import sys, io
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, NumberObject
writer=PdfWriter()
writer.clone_document_from_reader(PdfReader("testdata/manual.pdf"))
if sys.argv[1] == "crop": writer.pages[0].cropbox.upper_right=(500,700)
elif sys.argv[1] == "rotation": writer.pages[0][NameObject("/Rotate")]=NumberObject(45)
else: writer.pages[0].rotate(90)
memory=io.BytesIO()
writer.write(memory)
sys.stdout.buffer.write(memory.getvalue())
`
			command := exec.CommandContext(context.Background(), python, "-c", script, kind)
			bytes, err := command.Output()
			if err != nil {
				t.Fatal(err)
			}
			parser, err := pdfadapter.New(parserConfig(python))
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			document, err := parser.Parse(
				context.Background(),
				layout.Input{Reference: fixtureReference(), Data: bytes},
			)
			// Assert.
			if !errors.Is(err, ragy.ErrUnsupported) || len(document.Pages) != 0 {
				t.Fatal("unsupported geometry was guessed or partially exported")
			}
		})
	}
}
