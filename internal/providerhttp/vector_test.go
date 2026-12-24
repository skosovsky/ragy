package providerhttp

import (
	"encoding/json"
	"slices"
	"testing"
)

func TestVectorHoldsOnlyNumbers(t *testing.T) {
	for body, want := range map[string]Vector{
		`[1,-2.5,0]`: {1, -2.5, 0}, `[]`: {},
		`null`: nil, `[null]`: nil, `[1,null]`: nil, `["1"]`: nil, `[true]`: nil, `[1e39]`: nil, `"AAAA"`: nil,
	} {
		var got struct {
			Vector Vector `json:"vector"`
		}
		err := json.Unmarshal([]byte(`{"vector":`+body+`}`), &got)
		if (err == nil) != (want != nil) || (err == nil && !slices.Equal(got.Vector, want)) {
			t.Errorf("%s: %v, %v", body, got.Vector, err)
		}
	}
}
