//go:build !integration && !e2e

package tooling_test

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"github.com/santhosh-tekuri/jsonschema/v6"
)

func TestConformanceDataset(t *testing.T) {
	// Arrange: independently compile the corpus/split schema.
	base := filepath.Join(repoRoot(t), "examples/conformance/datasets/task19")
	schema, err := jsonschema.NewCompiler().Compile(filepath.Join(base, "schema.json"))
	if err != nil {
		t.Fatal(err)
	}
	corpus := decode(t, read(t, filepath.Join(base, "corpus.json"))).(map[string]any)
	if err := schema.Validate(corpus); err != nil {
		t.Fatal(err)
	}
	// Act / Assert: schema, reference eligibility, split independence and frozen hashes.
	docs := indexDocuments(t, corpus["documents"].([]any))
	seen := map[string]bool{}
	for _, split := range []string{"dev", "holdout"} {
		value := decode(t, read(t, filepath.Join(base, split+".json"))).(map[string]any)
		if err := schema.Validate(value); err != nil {
			t.Fatal(err)
		}
		validateSplit(t, split, value, docs, seen)
	}
	var manifest struct {
		SHA256 map[string]string `json:"sha256"`
	}
	if err := json.Unmarshal(read(t, filepath.Join(base, "manifest.json")), &manifest); err != nil {
		t.Fatal(err)
	}
	// The retired validator hash remains historical metadata; check all four dataset artifacts.
	for _, name := range []string{"corpus.json", "dev.json", "schema.json", "holdout.json"} {
		digest := manifest.SHA256[name]
		if fmt.Sprintf("%x", sha256.Sum256(read(t, filepath.Join(base, name)))) != digest {
			t.Fatalf("digest changed: %s", name)
		}
	}
}

type requiredFile struct {
	SplitSHA256  string `json:"split_sha256"`
	CorpusSHA256 string `json:"corpus_sha256"`
	Queries      []struct {
		QueryID string `json:"query_id"`
		Parts   []struct {
			PartID     string `json:"part_id"`
			DocumentID string `json:"document_id"`
			Excerpt    string `json:"excerpt"`
			Start      int    `json:"start"`
			End        int    `json:"end"`
		} `json:"parts"`
	} `json:"queries"`
}

// Mandatory parts have their own schema, manifest and hashes. The v1 relevance
// files keep the digests checked by TestConformanceDataset.
func TestRequiredPartsDataset(t *testing.T) {
	root := filepath.Join(repoRoot(t), "examples/conformance/datasets")
	schema, err := jsonschema.NewCompiler().Compile(filepath.Join(root, "required.schema.json"))
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		dir, split, manifest string
		queries              int
	}{
		{"task19", "dev", "required-manifest.json", 15},
		{"task19", "holdout", "required-manifest.json", 15},
		{"task19-v2", "calibration", "manifest.json", 14},
		{"task19-v2", "holdout", "manifest.json", 17},
	} {
		t.Run(tc.dir+"/"+tc.split, func(t *testing.T) {
			// Arrange.
			base := filepath.Join(root, tc.dir)
			name := "required-" + tc.split + ".json"
			data := read(t, filepath.Join(base, name))
			// Act.
			err := schema.Validate(decode(t, data))
			// Assert.
			if err != nil {
				t.Fatal(err)
			}
			checkManifest(t, base, tc.manifest, name)
			var required requiredFile
			if err := json.Unmarshal(data, &required); err != nil {
				t.Fatal(err)
			}
			if required.CorpusSHA256 != fileDigest(t, filepath.Join(base, "corpus.json")) ||
				required.SplitSHA256 != fileDigest(t, filepath.Join(base, tc.split+".json")) {
				t.Fatal("annotation describes different inputs")
			}
			if len(required.Queries) != tc.queries {
				t.Fatalf("queries=%d", len(required.Queries))
			}
			validateRequired(t, base, tc.split, required)
		})
	}
}

func TestClinicDataset(t *testing.T) {
	// Arrange.
	base := filepath.Join(repoRoot(t), "examples/conformance/datasets/task19-v2")
	schema, err := jsonschema.NewCompiler().Compile(filepath.Join(base, "schema.json"))
	if err != nil {
		t.Fatal(err)
	}
	corpus := decode(t, read(t, filepath.Join(base, "corpus.json"))).(map[string]any)
	// Act / Assert.
	if err := schema.Validate(corpus); err != nil {
		t.Fatal(err)
	}
	docs := indexDocuments(t, corpus["documents"].([]any))
	seen := map[string]bool{}
	for _, split := range []string{"calibration", "holdout"} {
		value := decode(t, read(t, filepath.Join(base, split+".json"))).(map[string]any)
		if err := schema.Validate(value); err != nil {
			t.Fatal(err)
		}
		validateQueries(t, split, value, docs, seen)
	}
	checkManifest(t, base, "manifest.json", "corpus.json", "calibration.json", "holdout.json", "schema.json")
}

func fileDigest(t *testing.T, path string) string {
	t.Helper()
	return fmt.Sprintf("%x", sha256.Sum256(read(t, path)))
}

func checkManifest(t *testing.T, base, manifestName string, names ...string) {
	t.Helper()
	var manifest struct {
		SHA256 map[string]string `json:"sha256"`
	}
	if err := json.Unmarshal(read(t, filepath.Join(base, manifestName)), &manifest); err != nil {
		t.Fatal(err)
	}
	for _, name := range names {
		if fileDigest(t, filepath.Join(base, name)) != manifest.SHA256[name] {
			t.Fatalf("digest changed: %s", name)
		}
	}
}

// Every answerable question names at least one part of a labeled current document.
func validateRequired(t *testing.T, base, split string, required requiredFile) {
	t.Helper()
	texts := map[string]string{}
	for _, d := range decode(t, read(t, filepath.Join(base, "corpus.json"))).(map[string]any)["documents"].([]any) {
		row := d.(map[string]any)
		texts[row["id"].(string)] = row["text"].(string)
	}
	labels := map[string]map[string]bool{}
	for _, q := range decode(t, read(t, filepath.Join(base, split+".json"))).(map[string]any)["queries"].([]any) {
		row := q.(map[string]any)
		for _, r := range row["qrels"].([]any) {
			id := row["id"].(string)
			if labels[id] == nil {
				labels[id] = map[string]bool{}
			}
			labels[id][r.(map[string]any)["document_id"].(string)] = true
		}
	}
	if len(labels) != len(required.Queries) {
		t.Fatal("answerable question without mandatory parts")
	}
	seen := map[string]bool{}
	for _, q := range required.Queries {
		for _, p := range q.Parts {
			key, text := q.QueryID+"\x00"+p.PartID, texts[p.DocumentID]
			if seen[key] || !labels[q.QueryID][p.DocumentID] || p.End > len(text) || p.Start >= p.End ||
				text[p.Start:p.End] != p.Excerpt {
				t.Fatalf("invalid part %s/%s", q.QueryID, p.PartID)
			}
			seen[key] = true
		}
	}
}

func indexDocuments(t *testing.T, rows []any) map[string]map[string]any {
	t.Helper()
	if len(rows) < 30 {
		t.Fatal("corpus reduced")
	}
	docs := map[string]map[string]any{}
	revisions := map[string]bool{}
	for _, d := range rows {
		row := d.(map[string]any)
		id := row["id"].(string)
		pair := fmt.Sprint(row["source_id"]) + "\x00" + fmt.Sprint(row["revision"])
		if docs[id] != nil || revisions[pair] {
			t.Fatal("duplicate document identity")
		}
		docs[id] = row
		revisions[pair] = true
	}
	for _, row := range docs {
		for _, r := range row["relations"].([]any) {
			if docs[r.(map[string]any)["target_id"].(string)] == nil {
				t.Fatal("dangling relation")
			}
		}
	}
	return docs
}

func validateSplit(
	t *testing.T,
	split string,
	value map[string]any,
	docs map[string]map[string]any,
	seen map[string]bool,
) {
	t.Helper()
	categories := validateQueries(t, split, value, docs, seen)
	for _, category := range []string{"lookup", "multihop", "no_answer", "harmful_rewrite", "duplicates", "conflicting_stale", "limited_scope", "multilingual", "malicious_instructions"} {
		if categories[category] < 2 {
			t.Fatalf("category %s reduced", category)
		}
	}
}

func validateQueries(
	t *testing.T,
	split string,
	value map[string]any,
	docs map[string]map[string]any,
	seen map[string]bool,
) map[string]int {
	t.Helper()
	categories := map[string]int{}
	for _, q := range value["queries"].([]any) {
		row := q.(map[string]any)
		for _, key := range []string{"id", "case_id", "text"} {
			v := row[key].(string)
			k := key + "\x00" + v
			if seen[k] || (key != "text" && !strings.HasPrefix(v, split+"-")) {
				t.Fatalf("invalid query identity %s", v)
			}
			seen[k] = true
		}
		categories[row["category"].(string)]++
		validateGold(t, row, docs)
	}
	return categories
}

func validateGold(t *testing.T, row map[string]any, docs map[string]map[string]any) {
	t.Helper()
	rels := row["qrels"].([]any)
	if row["answerable"] != (len(rels) > 0) {
		t.Fatal("answerability mismatch")
	}
	gold := map[string]bool{}
	for _, r := range rels {
		id := r.(map[string]any)["document_id"].(string)
		d := docs[id]
		if gold[id] || d == nil || d["current"] != true || (d["scope"] != "public" && d["scope"] != row["scope"]) {
			t.Fatalf("invalid gold %s", id)
		}
		gold[id] = true
	}
}

func TestRecordedCLIReceipts(t *testing.T) {
	// Arrange: historical responses, without model calls.
	base := filepath.Join("testdata", "recordings")
	for _, name := range []string{"text-cli-live-capture.json", "graph-cli-live-capture.json", "graph-cli-v2-capture.json", "text-cli-v2-capture.json"} {
		t.Run(name, func(t *testing.T) {
			capture := decode(t, read(t, filepath.Join(base, name))).(map[string]any)
			samples := capture["samples"].([]any)
			if prep, ok := capture["preparation"].(map[string]any); ok {
				if rows, ok := prep["extractions"].([]any); ok {
					samples = append(samples, rows...)
				}
			}
			// Act / Assert.
			for _, s := range samples {
				validateReceiptRow(t, s.(map[string]any))
			}
		})
	}
}

func validateReceiptRow(t *testing.T, row map[string]any) {
	t.Helper()
	calls, _ := row["cli_receipts"].([]any)
	if number(row["model_calls"]) != len(calls) {
		t.Fatal("model call count differs")
	}
	input, output := 0, 0
	for _, c := range calls {
		in, out := validateReceipt(t, c.(map[string]any))
		input += in
		output += out
	}
	if len(calls) > 0 && (number(row["input_tokens"]) != input || number(row["output_tokens"]) != output) {
		t.Fatal("row usage mismatch")
	}
	if _, sample := row["provider_price_state"]; sample && len(calls) > 0 &&
		(row["provider_price_state"] != "unavailable" || row["usage_known"] == true) {
		t.Fatal("unknown pricing lost")
	}
}

func validateReceipt(t *testing.T, call map[string]any) (int, int) {
	t.Helper()
	usage, ok := call["usage"].(map[string]any)
	if !ok || number(call["exit_code"]) != 0 || call["timed_out"] == true || call["tool_activity"] == true {
		t.Fatal("invalid receipt")
	}
	settlements, messages := 0, 0
	for _, e := range call["events"].([]any) {
		event := e.(map[string]any)
		switch event["type"] {
		case "turn.completed":
			settlements++
			u := event["usage"].(map[string]any)
			if number(u["input_tokens"]) != number(usage["input_tokens"]) ||
				number(u["output_tokens"]) != number(usage["output_tokens"]) {
				t.Fatal("settlement mismatch")
			}
		case "item.completed":
			if item, ok := event["item"].(map[string]any); ok && item["type"] == "agent_message" {
				messages++
			}
		}
	}
	if settlements != 1 || messages != 1 {
		t.Fatal("ambiguous receipt")
	}
	return number(usage["input_tokens"]), number(usage["output_tokens"])
}
