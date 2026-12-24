package providerhttp

import (
	"bytes"
	"encoding/json"

	ragy "github.com/skosovsky/ragy"
)

// Vector decodes a JSON array of numbers. encoding/json alone reads null as zero, which
// would turn a missing component into a valid one.
type Vector []float32

func (v *Vector) UnmarshalJSON(raw []byte) error {
	if bytes.Contains(raw, []byte("null")) {
		return ragy.ErrProtocol
	}
	return json.Unmarshal(raw, (*[]float32)(v))
}
