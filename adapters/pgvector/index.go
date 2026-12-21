package pgvector

import (
	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/embedding"
)

// ValidateHNSW checks the declared cosine space before host DDL for a vector
// HNSW index in pgvector 1.0. Exact search does not require this check.
func ValidateHNSW(space embedding.Space) error {
	if err := space.Validate(); err != nil {
		return err
	}
	if space.Metric != embedding.Cosine || space.Dimension > 2000 {
		return ragy.ErrUnsupported
	}
	return nil
}
