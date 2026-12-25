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

func TestSameJSON(t *testing.T) {
	for _, tc := range []struct {
		stored, encoded string
		same            bool
	}{
		{`{"a":[1,"x"],"b":null}`, `{ "b": null, "a": [1, "x"] }`, true},
		{`[3.2e-7]`, `[0.00000032]`, true},
		{`[0.00000032]`, `[3.2e-7]`, true},
		{`[1e+21]`, `[1000000000000000000000]`, true},
		{`[-0.0]`, `[-0]`, true},
		{`[5.0]`, `[5]`, true},
		{`[0e-1000000]`, `[0]`, true},
		{`[0e9223372036854775808]`, `[0]`, true},
		// Go writes this float as an integer, a C library with seventeen digits.
		{`[1.7956635723501489e+20]`, `[179566357235014900000]`, true},
		{`[3.2e-7]`, `[3.3e-7]`, false},
		// Go writes the shortest decimal of 2^60. A store may write the exact one.
		{`[1152921504606846976]`, `[1152921504606847000]`, true},
		{`[1267650600228229401496703205376]`, `[1.2676506002282294e+30]`, true},
		{`[1152921504606846977]`, `[1152921504606847000]`, false},
		// A host type that rounds a stored integer has not kept it.
		{`[1000000000000000000000]`, `[1e+21]`, true},
		{`[12345678901234567000000000]`, `[1.2345678901234567e+25]`, true},
		{`[9007199254740993]`, `[9007199254740992]`, false},
		{`[1000000000000000040000]`, `[1e+21]`, false},
		// A custom host encoder may emit an exponent that is too costly to expand.
		{`[0]`, `[1e-999999999]`, false},
		{`[0]`, `[1e-1000000]`, false},
		{`[1]`, `[1e999999999]`, false},
		{`[1]`, `["1"]`, false},
		{`[1]`, `[true]`, false},
		{`["1.0"]`, `["1"]`, false},
		{`[1,2]`, `[1]`, false},
		{`{"a":null}`, `{}`, false},
		{`{"a":null}`, `{"b":null}`, false},
		{`{}`, `[]`, false},
		{`{}`, `null`, false},
	} {
		t.Run(tc.stored+tc.encoded, func(t *testing.T) {
			// Act, Assert
			if sameJSON([]byte(tc.stored), []byte(tc.encoded)) != tc.same {
				t.Fatalf("want same %t", tc.same)
			}
		})
	}
}
