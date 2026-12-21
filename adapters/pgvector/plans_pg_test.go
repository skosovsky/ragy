//go:build integration

package pgvector

import (
	"os"
	"strings"
	"testing"
)

func TestIntegrationFilteredPlans(t *testing.T) {
	// Arrange. The SQL fixture owns a single repeatable-read snapshot.
	script, err := os.ReadFile("testdata/filtered_plans.sql")
	if err != nil {
		t.Fatal(err)
	}
	db := newPostgresDB(t)
	// Act.
	rows, err := db.command(t.Context(), string(script))
	// Assert. Check execution paths, not a fixed machine-dependent timing.
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 10 {
		t.Fatalf("expected three plan pairs, three summaries and halfvec: %v", rows)
	}
	for _, row := range rows {
		t.Log(strings.Join(row, " "))
		switch row[0] {
		case "exact":
			if !strings.Contains(row[2], "Seq Scan") {
				t.Fatal(row)
			}
		case "ann":
			if !strings.Contains(row[2], "Index Scan using docs_hnsw") {
				t.Fatal(row)
			}
		case "halfvec":
			if !strings.Contains(row[2], "Index Scan using half_hnsw") {
				t.Fatal(row)
			}
		case "metrics":
			if row[2] != "20" {
				t.Fatal(row)
			}
		default:
			t.Fatal(row)
		}
	}
}
