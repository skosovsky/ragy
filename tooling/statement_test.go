//go:build !integration && !e2e

package tooling_test

import (
	"bytes"
	"path/filepath"
	"testing"
)

// The example reads the same layouts that the PDF adapter test compares with the
// engine output. Separate modules cannot share the files, so the copies must match.
func TestStatementLayoutsMatchAcrossModules(t *testing.T) {
	for _, name := range []string{"statement-r2.json", "statement-r3.json"} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			parsed := read(t, filepath.Join("..", "adapters", "pdf", "testdata", name))
			// Act.
			example := read(t, filepath.Join("..", "examples", "table-cells", "testdata", name))
			// Assert.
			if len(parsed) == 0 || !bytes.Equal(parsed, example) {
				t.Fatal("the example uses another layout than the PDF adapter")
			}
		})
	}
}
