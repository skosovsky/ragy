package pgvector

import (
	"errors"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/embedding"
)

func TestValidateHNSW(t *testing.T) {
	for _, tc := range []struct {
		dim    int
		metric embedding.Metric
		want   error
	}{
		{1536, embedding.Cosine, nil}, {2000, embedding.Cosine, nil},
		{2001, embedding.Cosine, ragy.ErrUnsupported}, {3072, embedding.Cosine, ragy.ErrUnsupported},
		{0, embedding.Cosine, ragy.ErrInvalidArgument}, {2, embedding.Dot, ragy.ErrUnsupported},
	} {
		// Arrange.
		space := fixtureSpace()
		space.Dimension, space.Metric = tc.dim, tc.metric
		// Act.
		err := ValidateHNSW(space)
		// Assert.
		if !errors.Is(err, tc.want) {
			t.Errorf("dimension=%d metric=%s error=%v", tc.dim, tc.metric, err)
		}
	}
}
