package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/skosovsky/ragy/source"
)

const (
	datasetSchema  = "rental-context/v1"
	publicScope    = "public"
	formatHTML     = "html"
	formatMarkdown = "markdown"
	// transformation names the text extraction, section grammar and chunk settings.
	// Any change to them needs a new value and a full rebuild.
	transformation = "rental-text-v1/markdown-fences-v2/recursive-240"
)

type inputs struct {
	Documents []rentalDocument
	Queries   []rentalQuery
}

type corpusFile struct {
	Schema    string           `json:"schema_version"`
	Dataset   string           `json:"dataset_id"`
	Documents []rentalDocument `json:"documents"`
}

type splitFile struct {
	Schema  string        `json:"schema_version"`
	Dataset string        `json:"dataset_id"`
	Split   string        `json:"split"`
	Queries []rentalQuery `json:"queries"`
}

type rentalDocument struct {
	ID       string `json:"document_id"`
	Split    string `json:"split"`
	Revision string `json:"revision"`
	Scope    string `json:"scope"`
	Format   string `json:"format"`
	Text     string `json:"text"`
}

type rentalQuery struct {
	ID    string       `json:"query_id"`
	Scope string       `json:"scope"`
	Text  string       `json:"text"`
	Parts []rentalPart `json:"parts"`
}

// rentalPart is one mandatory excerpt. It occurs exactly once in the retained text.
type rentalPart struct {
	ID       string `json:"part_id"`
	Kind     string `json:"kind"`
	Document string `json:"document_id"`
	Excerpt  string `json:"excerpt"`
}

// retained is the stored revision that every citation refers to.
type retained struct {
	reference source.Reference
	scope     string
	text      string
	outline   []heading
}

func (r retained) location(span source.ByteSpan) source.Locator {
	return source.Locator{Reference: r.reference, Kind: source.TextLocation, Span: span}
}

func load(dataset, split string) (inputs, error) {
	var corpus corpusFile
	if err := decodeFile(filepath.Join(dataset, "corpus.json"), &corpus); err != nil {
		return inputs{}, err
	}
	var queries splitFile
	if err := decodeFile(filepath.Join(dataset, split+".json"), &queries); err != nil {
		return inputs{}, err
	}
	if corpus.Schema != datasetSchema || queries.Schema != datasetSchema ||
		corpus.Dataset != queries.Dataset || queries.Split != split || len(queries.Queries) == 0 {
		return inputs{}, errors.New("dataset files do not match")
	}
	return inputs{Documents: corpus.Documents, Queries: queries.Queries}, nil
}

func decodeFile(path string, target any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return strict(data, target)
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

// checkParts rejects an annotation that does not name one place in an
// authorized document of the stored corpus.
func checkParts(store map[string]retained, queries []rentalQuery) error {
	seen := map[string]bool{}
	for _, q := range queries {
		if q.ID == "" || seen[q.ID] || len(q.Parts) == 0 {
			return fmt.Errorf("invalid query %q", q.ID)
		}
		seen[q.ID] = true
		ids := []string{}
		for _, p := range q.Parts {
			doc, exists := store[p.Document]
			if !exists || !readable(doc.scope, q.Scope) || slices.Contains(ids, p.ID) ||
				p.Excerpt == "" || strings.Count(doc.text, p.Excerpt) != 1 {
				return fmt.Errorf("query %s: part %q is not a unique readable excerpt", q.ID, p.ID)
			}
			ids = append(ids, p.ID)
		}
	}
	return nil
}

func readable(scope, reader string) bool { return scope == publicScope || scope == reader }
