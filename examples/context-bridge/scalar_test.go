package bridge

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"
)

func TestJSONNumberLimits(t *testing.T) {
	for _, tc := range []struct {
		literal string
		valid   bool
	}{
		{"0", true}, {"-0", true}, {"0.000", true}, {"0e-1000000", true}, {"-0.0E+5", true},
		{strconv.FormatFloat(math.SmallestNonzeroFloat64, 'g', -1, 64), true},
		{strconv.FormatFloat(math.MaxFloat64, 'g', -1, 64), true},
		{strconv.FormatUint(math.MaxUint64, 10), true},
		{"0." + strings.Repeat("1", maxNumberBytes-2), true},
		{"0." + strings.Repeat("1", maxNumberBytes-1), false},
		{"1e-400", false}, {"-0.1e-1000000", false}, {"1e400", false},
	} {
		t.Run(tc.literal[:min(len(tc.literal), 24)]+"/"+strconv.Itoa(len(tc.literal)), func(t *testing.T) {
			// Act
			err := validateJSONScalar(json.Number(tc.literal))
			// Assert
			if (err == nil) != tc.valid {
				t.Fatalf("error %v, want valid %t", err, tc.valid)
			}
		})
	}
}
