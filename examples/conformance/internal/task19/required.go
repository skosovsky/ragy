package task19

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
)

const requiredSchemaVersion = "1.0.0"

// Requirements names the evidence a request must carry. It is versioned apart
// from relevance labels: a graded document is not automatically mandatory.
type Requirements struct {
	SchemaVersion string          `json:"schema_version"`
	DatasetID     string          `json:"dataset_id"`
	Split         string          `json:"split"`
	CorpusSHA256  string          `json:"corpus_sha256"`
	SplitSHA256   string          `json:"split_sha256"`
	Queries       []RequiredQuery `json:"queries"`
}

// RequiredQuery lists parts of one question.
type RequiredQuery struct {
	QueryID string         `json:"query_id"`
	Parts   []RequiredPart `json:"parts"`
}

// RequiredPart is an exact byte interval of one current document.
type RequiredPart struct {
	PartID     string `json:"part_id"`
	DocumentID string `json:"document_id"`
	Excerpt    string `json:"excerpt"`
	Start      int    `json:"start"`
	End        int    `json:"end"`
}

// For returns the parts of one question, or nil when none are mandatory.
func (r Requirements) For(query string) []RequiredPart {
	for _, q := range r.Queries {
		if q.QueryID == query {
			return q.Parts
		}
	}
	return nil
}

// Inputs are the three validated files of one evaluation.
type Inputs struct {
	Corpus   Corpus
	Split    Split
	Required Requirements
	raw      [3][]byte
}

// Load reads the files once, so hashes describe exactly the evaluated bytes.
func Load(corpusPath, splitPath, requiredPath string) (Inputs, error) {
	var raw [3][]byte
	for i, path := range []string{corpusPath, splitPath, requiredPath} {
		data, err := os.ReadFile(path)
		if err != nil {
			return Inputs{}, err
		}
		raw[i] = data
	}
	return parse(raw[0], raw[1], raw[2])
}

func parse(corpus, split, required []byte) (Inputs, error) {
	in := Inputs{raw: [3][]byte{corpus, split, required}}
	if err := errors.Join(
		json.Unmarshal(corpus, &in.Corpus),
		json.Unmarshal(split, &in.Split),
		strict(required, &in.Required),
	); err != nil {
		return Inputs{}, err
	}
	if err := Validate(in.Corpus, in.Split); err != nil {
		return Inputs{}, err
	}
	r := in.Required
	if r.SchemaVersion != requiredSchemaVersion || r.DatasetID != in.Corpus.DatasetID || r.Split != in.Split.Split ||
		r.CorpusSHA256 != Digest(corpus) || r.SplitSHA256 != Digest(split) || len(r.Queries) == 0 {
		return Inputs{}, errors.New("required parts describe different inputs")
	}
	seen := map[string]bool{}
	for _, q := range r.Queries {
		if seen[q.QueryID] {
			return Inputs{}, fmt.Errorf("duplicate required query %q", q.QueryID)
		}
		seen[q.QueryID] = true
		if err := validateParts(in, q); err != nil {
			return Inputs{}, err
		}
	}
	return in, nil
}

func strict(data []byte, target any) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		return err
	}
	if _, err := decoder.Token(); !errors.Is(err, io.EOF) {
		return errors.New("trailing data")
	}
	return nil
}

func validateParts(in Inputs, required RequiredQuery) error {
	i := slices.IndexFunc(in.Split.Queries, func(q Query) bool { return q.ID == required.QueryID })
	if i < 0 || len(required.Parts) == 0 {
		return fmt.Errorf("invalid required query %q", required.QueryID)
	}
	seen := map[string]bool{}
	for _, p := range required.Parts {
		// Validate already checked that every labeled document is current and in scope.
		labeled := slices.ContainsFunc(
			in.Split.Queries[i].Qrels,
			func(r Qrel) bool { return r.DocumentID == p.DocumentID },
		)
		d := slices.IndexFunc(in.Corpus.Documents, func(d Document) bool { return d.ID == p.DocumentID })
		if p.PartID == "" || seen[p.PartID] || !labeled || d < 0 || p.Excerpt == "" {
			return fmt.Errorf("invalid required part %s/%s", required.QueryID, p.PartID)
		}
		seen[p.PartID] = true
		text := in.Corpus.Documents[d].Text
		if p.Start < 0 || p.End > len(text) || p.Start >= p.End || text[p.Start:p.End] != p.Excerpt {
			return fmt.Errorf("required part %s/%s does not match its source", required.QueryID, p.PartID)
		}
	}
	return nil
}
