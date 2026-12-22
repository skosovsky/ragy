package task19

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

const datasets = "../../datasets/"

func readFile(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestRequirementsBindUnchangedInputs(t *testing.T) {
	for _, name := range []string{"task19/dev", "task19/holdout", "task19-v2/calibration", "task19-v2/holdout"} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			dir, split, _ := strings.Cut(name, "/")
			base := datasets + dir + "/"
			// Act.
			in, err := Load(base+"corpus.json", base+split+".json", base+"required-"+split+".json")
			// Assert.
			if err != nil {
				t.Fatal(err)
			}
			if len(in.Required.Queries) == 0 {
				t.Fatal("empty annotation")
			}
		})
	}
}

func TestRequirementsRejectDamage(t *testing.T) {
	// Arrange.
	base := datasets + "task19/"
	cb, sb, rb := readFile(t, base+"corpus.json"), readFile(t, base+"dev.json"), readFile(t, base+"required-dev.json")
	for name, change := range map[string]func(*Requirements){
		"version":       func(r *Requirements) { r.SchemaVersion = "2.0.0" },
		"corpus":        func(r *Requirements) { r.CorpusSHA256 = strings.Repeat("0", 64) },
		"split":         func(r *Requirements) { r.SplitSHA256 = strings.Repeat("0", 64) },
		"split-name":    func(r *Requirements) { r.Split = "holdout" },
		"empty":         func(r *Requirements) { r.Queries = nil },
		"no-parts":      func(r *Requirements) { r.Queries[0].Parts = nil },
		"unknown-query": func(r *Requirements) { r.Queries[0].QueryID = "none" },
		"no-answer":     func(r *Requirements) { r.Queries[0].QueryID = "dev-q05" },
		"duplicate":     func(r *Requirements) { r.Queries[1].QueryID = r.Queries[0].QueryID },
		"same-part":     func(r *Requirements) { r.Queries[2].Parts[1].PartID = r.Queries[2].Parts[0].PartID },
		"not-qrel":      func(r *Requirements) { r.Queries[0].Parts[0].DocumentID = "d09" },
		"offset":        func(r *Requirements) { r.Queries[0].Parts[0].Start++ },
		"range":         func(r *Requirements) { r.Queries[0].Parts[0].End = 1 << 20 },
		"excerpt":       func(r *Requirements) { r.Queries[0].Parts[0].Excerpt = "changed" },
	} {
		t.Run(name, func(t *testing.T) {
			var r Requirements
			if err := json.Unmarshal(rb, &r); err != nil {
				t.Fatal(err)
			}
			change(&r)
			changed, _ := json.Marshal(r)
			// Act.
			_, err := parse(cb, sb, changed)
			// Assert.
			if err == nil {
				t.Fatal("damaged annotation accepted")
			}
		})
	}
	if _, err := parse(cb, sb, []byte(`{"unknown":1}`)); err == nil {
		t.Fatal("unknown field accepted")
	}
}
