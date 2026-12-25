package bridge_test

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/skosovsky/contexty"

	"github.com/skosovsky/ragy/retrieval"

	bridge "github.com/skosovsky/ragy/examples/context-bridge"
)

// TestV011SnapshotsDecode guards A6-01: snapshots written by the unchanged
// v0.11.1 example, including normalized and mixed score scales, still decode
// under host.retrieval-context/1 with their score evidence intact.
func TestV011SnapshotsDecode(t *testing.T) {
	for _, tc := range []struct {
		name   string
		state  retrieval.ScoreState
		scales int
	}{
		{"absent", retrieval.ScoreAbsent, 0},
		{"zero", retrieval.ScorePresent, 1},
		{"incompatible", retrieval.ScorePresent, 2},
		{"normalized", retrieval.ScoreNormalized, 1},
		{"large-ranks", retrieval.ScoreAbsent, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange
			raw, err := os.ReadFile(filepath.Join("testdata", "v0.11.1", tc.name+".json"))
			check(t, err)
			// Act
			decoded, err := bridge.Decode[uncertainty](
				t.Context(),
				raw,
				bridge.Registry[uncertainty]("host.uncertainty/1"),
			)
			// Assert: no stored-data migration; score states and scales are preserved as written.
			check(t, err)
			scales := map[retrieval.ScoreSemantics]bool{}
			for _, input := range decoded.Evidence.Inputs {
				if input.ScoreState != tc.state {
					t.Fatalf("score state %v, want %v", input.ScoreState, tc.state)
				}
				if input.ScoreState.IsScored() {
					scales[input.ScoreSemantics] = true
				}
			}
			if len(decoded.Evidence.Inputs) != 2 || len(scales) != tc.scales {
				t.Fatalf("inputs %d scales %v", len(decoded.Evidence.Inputs), scales)
			}
		})
	}
}

// recoverV011 follows the recovery steps of docs/context-bridge-migration.md.
func recoverV011(t *testing.T, raw []byte) ([]byte, error) {
	t.Helper()
	var wire map[string]json.RawMessage
	check(t, json.Unmarshal(raw, &wire))
	var extensions []struct {
		TypeID  string          `json:"type_id"`
		Payload json.RawMessage `json:"payload"`
	}
	check(t, json.Unmarshal(wire["extensions"], &extensions))
	var side bridge.Sidecar[uncertainty]
	check(t, json.Unmarshal(extensions[0].Payload, &side))
	var err error
	extensions[0].Payload, err = json.Marshal(side)
	check(t, err)
	wire["extensions"], err = json.Marshal(extensions)
	check(t, err)
	raw, err = json.Marshal(wire)
	check(t, err)
	codec := contexty.MessageCodec{Extensions: bridge.Registry[uncertainty]("host.uncertainty/1")}
	msg, err := contexty.UnmarshalMessageJSON(raw, codec)
	if err != nil {
		return nil, err
	}
	return contexty.MarshalMessageJSON(msg, codec)
}

func TestV011RespelledSnapshotRecovery(t *testing.T) {
	stored, err := os.ReadFile(filepath.Join("testdata", "v0.11.1", "absent.json"))
	check(t, err)
	registry := bridge.Registry[uncertainty]("host.uncertainty/1")
	for _, tc := range []struct {
		name, pattern, to string
		recovered         bool
	}{
		{"message-null", `"annotations":`, `"actor":null,"annotations":`, true},
		{"omitted-zero", `"score_history":null,`, ``, true},
		{"null-zero", `"score_semantics":""`, `"score_semantics":null`, true},
		{"typed-case", `"state":"unknown"`, `"State":"unknown"`, true},
		{"changed-value", `"artifact_id":"index-record-0"`, `"artifact_id":"index-record-9"`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange
			var compact bytes.Buffer
			check(t, json.Compact(&compact, stored))
			raw := bytes.ReplaceAll(compact.Bytes(), []byte(tc.pattern), []byte(tc.to))
			if bytes.Equal(raw, compact.Bytes()) {
				t.Fatal("fixture mismatch")
			}
			if _, err := bridge.Decode[uncertainty](t.Context(), raw, registry); err == nil {
				t.Fatal("accepted a respelled snapshot")
			}
			// Act
			clean, err := recoverV011(t, raw)
			// Assert: encoding again repairs the spelling and cannot hide a changed value.
			if (err == nil) != tc.recovered {
				t.Fatalf("error %v, want recovered %t", err, tc.recovered)
			}
			if err != nil {
				return
			}
			got, err := bridge.Decode[uncertainty](t.Context(), clean, registry)
			check(t, err)
			if got.Evidence.Text == "" || len(got.Evidence.Inputs) != 2 {
				t.Fatal("recovered snapshot lost evidence")
			}
		})
	}
}
