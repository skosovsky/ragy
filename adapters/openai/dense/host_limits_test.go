package dense_test

import (
	"context"
	"errors"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	root "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

func TestHostTokenAdmission(t *testing.T) {
	for _, tc := range []struct {
		name       string
		full, last int
		allow      bool
	}{
		{"input", 0, 8192, true}, {"input-over", 0, 8193, false},
		{"batch", 36, 5088, true}, {"batch-over", 36, 5089, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange. The synthetic tokenizer counts one token per ASCII byte.
			inputs := make([]string, tc.full+1)
			for idx := range tc.full {
				inputs[idx] = strings.Repeat("a", 8192)
			}
			inputs[tc.full] = strings.Repeat("x", tc.last)
			calls := 0
			send := func(_ context.Context, _ root.Request) (root.Result, error) { calls++; return root.Result{}, nil }
			count := func(_ context.Context, s string) (int, error) { return len(s), nil }
			// Act.
			_, err := embedWithinLimits(
				t.Context(),
				root.Request{Inputs: inputs, Purpose: embedding.Document},
				count,
				send,
			)
			// Assert.
			if tc.allow && (calls != 1 || err != nil) ||
				!tc.allow && (calls != 0 || !errors.Is(err, ragy.ErrInvalidArgument)) {
				t.Fatalf("calls=%d err=%v", calls, err)
			}
		})
	}
}
