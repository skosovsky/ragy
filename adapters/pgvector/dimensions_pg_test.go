//go:build integration

package pgvector

import (
	"fmt"
	"strings"
	"testing"

	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/retrieval"
)

func TestIntegrationPostgresDimensionsAudit(t *testing.T) {
	// Arrange.
	db := newPostgresDB(t)
	for _, dim := range []int{1536, 2000, 2001, 3072} {
		space := fixtureSpace()
		space.Dimension = dim
		table := fmt.Sprintf("docs_%d", dim)
		if _, err := db.command(t.Context(), fmt.Sprintf("CREATE TABLE %s (v vector(%d));", table, dim)); err != nil {
			t.Fatal(err)
		}
		// Act. Probe the server independently even when preflight refused.
		admission := ValidateHNSW(space)
		_, err := db.command(t.Context(), "CREATE INDEX ON "+table+" USING hnsw (v vector_cosine_ops);")
		// Assert.
		t.Logf("vector(%d) admission=%v DDL=%v", dim, admission, err)
		if dim <= 2000 {
			if admission != nil || err != nil {
				t.Fatal(admission, err)
			}
		} else if admission == nil || err == nil || !strings.Contains(err.Error(), "2000") {
			t.Fatal(admission, err)
		}
	}
	rows, err := db.command(t.Context(), `INSERT INTO docs_3072 SELECT array_fill(1::real,ARRAY[3072])::vector;
 SELECT vector_dims(v) FROM docs_3072 ORDER BY v <=> array_fill(1::real,ARRAY[3072])::vector LIMIT 1;`)
	if err != nil || len(rows) != 1 || rows[0][0] != "3072" {
		t.Fatal(rows, err)
	}
}

func TestIntegrationExactWideVector(t *testing.T) {
	// Arrange.
	db := newPostgresDB(t)
	if _, err := db.command(
		t.Context(),
		"CREATE TABLE wide_docs (id text PRIMARY KEY, content text NOT NULL, attributes jsonb NOT NULL, vector vector(3072) NOT NULL);",
	); err != nil {
		t.Fatal(err)
	}
	space := fixtureSpace()
	space.Dimension = 3072
	index, err := New(
		db,
		Config[integerWireMeta]{Table: "wide_docs", Schema: integerWireSchema(t), Space: space},
		&canonicalCodec{},
	)
	if err != nil {
		t.Fatal(err)
	}
	v := make([]float32, space.Dimension)
	v[len(v)-1] = 1
	if err = index.Upsert(
		t.Context(),
		[]dense.Record[integerWireMeta]{
			{ID: "last", Content: "wide", Vector: v, Space: space, Meta: integerWireMeta{Tenant: 1}},
		},
	); err != nil {
		t.Fatal(err)
	}
	// Act.
	result, err := retrieveStore(t.Context(), index, "", retrieval.RetrieveOptions{TopK: 1, Space: space, Vector: v})
	// Assert.
	if err != nil || result.Len() != 1 || result.Documents()[0].ID != "last" {
		t.Fatal(result, err)
	}
}
