//go:build darwin || linux

package dense_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"hash/fnv"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	client "github.com/skosovsky/ragy/adapters/jina/dense"
	root "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/dense/persistent"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/lifecycle/filestore"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// This example moves an index from jina-embeddings-v3 to a v5 text model and back. It shows
// the part that depends on the adapter. Rights, copies, approval limits and recovery are in
// examples/space-switch.

const (
	corpus = "handbook"
	target = "dense"
)

type (
	noMeta struct{}
	record = persistent.Record[noMeta]
	text   struct{ Key, Text string }
)

// pair is one client with its own ledger and index. Nothing in it is shared with another.
type pair struct {
	client   *client.Client
	ledger   *filestore.Store
	index    *persistent.Adapter[noMeta]
	executor *lifecycle.Executor[[]record]
	applied  int
}

func openPair(directory, url, model string, dimension int) (*pair, error) {
	c, err := client.New(client.Config{
		APIKey: "local-fixture", BaseURL: url,
		Space: embedding.Space{
			Model: model, ModelRevision: "unobserved", Configuration: "whole-text/v1",
			VectorSpace: model + "/retrieval", Dimension: dimension, Metric: embedding.Cosine,
		},
	})
	if err != nil {
		return nil, err
	}
	p := &pair{client: c}
	if p.ledger, err = filestore.New(filepath.Join(directory, "ledger"), 1<<20); err != nil {
		return nil, err
	}
	schema, err := filter.NewSchema().Build()
	if err != nil {
		return nil, err
	}
	p.index, err = persistent.New(persistent.Config[noMeta]{
		Root: filepath.Join(directory, "index"), Namespace: corpus, Target: target, Store: p.ledger,
		Schema: schema, Space: c.Space(), CloneMeta: func(m noMeta) (noMeta, error) { return m, nil },
		MaxCatalogBytes: 1 << 20, MaxPayloadBytes: 1 << 20, MaxRecords: 100, MaxScanRecords: 100,
	})
	if err != nil {
		return nil, err
	}
	p.executor, err = lifecycle.NewExecutor(lifecycle.ExecutorConfig[[]record]{
		Now: time.Now, Store: p.ledger,
		ClonePayload: func(r []record) ([]record, error) { return r, nil },
		ValidatePayload: func(m lifecycle.Manifest, r []record) error {
			if fingerprint(r) != m.Payload {
				return ragy.ErrInvalidArgument
			}
			return nil
		},
		Targets: []lifecycle.Registration[[]record]{{Name: target, Port: p.index}},
	})
	return p, err
}

// catchUp encodes the texts that the pair has not applied yet, in one request.
func (p *pair) catchUp(ctx context.Context, texts []text) error {
	rest := texts[p.applied:]
	if len(rest) == 0 {
		return nil
	}
	var inputs []string
	for _, t := range rest {
		inputs = append(inputs, t.Text)
	}
	encoded, err := p.client.Embed(ctx, root.Request{Inputs: inputs, Purpose: embedding.Document})
	if err != nil {
		return err
	}
	for i, t := range rest {
		if err = p.publish(ctx, t, encoded.Embeddings[i]); err != nil {
			return err
		}
		p.applied++
	}
	return nil
}

func (p *pair) publish(ctx context.Context, t text, vector root.Embedding) error {
	original := source.Reference{
		Namespace: corpus, Source: t.Key, Revision: fingerprint(t.Text), Transformation: "whole-text/v1",
		AccessFingerprint: "all", Artifact: "text", Representation: "text",
	}
	mapped, err := source.OriginalText(source.Locator{
		Reference: original, Kind: source.TextLocation, Span: source.ByteSpan{Start: 0, End: len(t.Text)},
	}, t.Text)
	if err != nil {
		return err
	}
	indexed := original
	indexed.Transformation, indexed.Representation = fingerprint(p.client.Space()), "dense-vector"
	records := []record{{Reference: indexed, SourceMapping: mapped, Value: root.Record[noMeta]{
		ID: indexed.Artifact, Content: mapped.Text(), Space: vector.Space, Vector: vector.Vector,
	}}}
	plan := lifecycle.Manifest{
		ID: fingerprint(indexed), Key: fingerprint(indexed), Payload: fingerprint(records), State: lifecycle.Planned,
		Identity: lifecycle.Identity{
			Namespace: corpus, Source: original.Source, Revision: original.Revision, Content: original.Revision,
			Transformation: indexed.Transformation, Access: original.AccessFingerprint,
		},
		Targets: []lifecycle.Target{{
			Name: target, Required: true, State: lifecycle.TargetPending,
			Artifacts: []lifecycle.Artifact{{Reference: indexed, Supports: []source.Reference{original}}},
		}},
	}
	if _, err = p.executor.Prepare(ctx, plan); err != nil {
		return err
	}
	if _, err = p.executor.Stage(ctx, corpus, plan.ID, target, records); err != nil {
		return err
	}
	_, err = p.executor.Publish(ctx, corpus, plan.ID)
	return err
}

// ask encodes the question with the client of the same pair.
func (p *pair) ask(ctx context.Context, question string) (string, error) {
	encoded, err := p.client.Embed(ctx, root.Request{Inputs: []string{question}, Purpose: embedding.Query})
	if err != nil {
		return "", err
	}
	return p.nearest(ctx, encoded.Embeddings[0])
}

func (p *pair) nearest(ctx context.Context, query root.Embedding) (string, error) {
	publication, err := lifecycle.CapturePublication(ctx, p.ledger, corpus, []string{target})
	if err != nil {
		return "", err
	}
	read, err := access.UnrestrictedAt(publication)
	if err != nil {
		return "", err
	}
	found, err := p.index.Retrieve(ctx, retrieval.Query[persistent.Intent]{
		Read: read, Intent: persistent.Intent{Embedding: query}, Options: retrieval.RetrieveOptions{TopK: 1},
	})
	if err != nil {
		return "", err
	}
	if len(found.Documents()) == 0 {
		return "", nil
	}
	return found.Documents()[0].Content, nil
}

func fingerprint(value any) string {
	encoded, err := json.Marshal(value)
	if err != nil {
		panic(err)
	}
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}

// host keeps the texts and the one decision which pair is read.
type host struct {
	texts    []text
	pairs    map[string]*pair
	active   string
	previous string
}

func (h *host) add(ctx context.Context, t text) error {
	h.texts = append(h.texts, t)
	return h.pairs[h.active].catchUp(ctx, h.texts)
}

// move brings the pair to the last text, checks its answers and only then selects it.
func (h *host) move(ctx context.Context, name string, questions map[string]string) error {
	p := h.pairs[name]
	if err := p.catchUp(ctx, h.texts); err != nil {
		return err
	}
	for question, want := range questions {
		if got, err := p.ask(ctx, question); err != nil || got != want {
			return errors.Join(errors.New("the pair gives another answer"), err)
		}
	}
	h.active, h.previous = name, h.active
	return nil
}

func openHost(t *testing.T, url, model string, dimension int) *host {
	t.Helper()
	h := &host{pairs: map[string]*pair{}, active: "old", texts: []text{
		{"vacation", "Vacation is approved by the head of the team."},
		{"sick", "A sick note is sent on the first day."},
		{"travel", "Tickets are bought by the travel desk."},
	}}
	folder := t.TempDir()
	for name, m := range map[string]string{"old": "jina-embeddings-v3", "new": model} {
		p, err := openPair(filepath.Join(folder, name), url, m, dimension)
		if err != nil {
			t.Fatal(err)
		}
		h.pairs[name] = p
	}
	if err := h.pairs["old"].catchUp(t.Context(), h.texts); err != nil {
		t.Fatal(err)
	}
	return h
}

func TestChangeOfTheModelAndBack(t *testing.T) {
	for model, dimension := range map[string]int{
		"jina-embeddings-v5-text-small": 1024, "jina-embeddings-v5-text-nano": 768,
	} {
		t.Run(model, func(t *testing.T) {
			// Arrange
			server := httptest.NewServer(&localService{refuse: map[string]bool{}})
			defer server.Close()
			h := openHost(t, server.URL, model, dimension)
			questions := map[string]string{
				"who approved vacation": h.texts[0].Text, "where is the sick note sent": h.texts[1].Text,
			}

			// Act: the new index is built, read and selected. A later text goes to it only.
			if err := h.move(t.Context(), "new", questions); err != nil {
				t.Fatal(err)
			}
			parking := text{"parking", "Parking places are given by the office manager."}
			if err := h.add(t.Context(), parking); err != nil {
				t.Fatal(err)
			}
			behind := h.pairs["old"].applied
			questions["who gives parking places"] = parking.Text

			// The old pair first receives the later text, then it is selected again.
			back := h.move(t.Context(), h.previous, questions)

			// Assert
			got, err := h.pairs[h.active].ask(t.Context(), "parking places")
			if back != nil || err != nil || h.active != "old" || behind != 3 || got != parking.Text {
				t.Fatalf("pair %q answers %q after %d texts, %v, %v", h.active, got, behind, back, err)
			}
		})
	}
}

func TestFailedBuildLeavesTheOldPair(t *testing.T) {
	const model = "jina-embeddings-v5-text-small"
	service := &localService{refuse: map[string]bool{model: true}}
	server := httptest.NewServer(service)
	defer server.Close()
	h := openHost(t, server.URL, model, 1024)
	if err := h.move(t.Context(), "new", nil); err == nil || h.active != "old" {
		t.Fatalf("active %q, %v", h.active, err)
	}
	service.set(model, false)
	if err := h.move(t.Context(), "new", map[string]string{"vacation": "another answer"}); err == nil ||
		h.active != "old" {
		t.Fatalf("active %q, %v", h.active, err)
	}
	if got, err := h.pairs[h.active].ask(t.Context(), "sick note"); err != nil || got != h.texts[1].Text {
		t.Fatalf("answer %q, %v", got, err)
	}
}

// The index of one model refuses a question of another, although the length is the same.
func TestIndexRefusesAnotherModel(t *testing.T) {
	server := httptest.NewServer(&localService{refuse: map[string]bool{}})
	defer server.Close()
	h := openHost(t, server.URL, "jina-embeddings-v5-text-small", 1024)
	if err := h.move(t.Context(), "new", nil); err != nil {
		t.Fatal(err)
	}
	for asked, read := range map[string]string{"old": "new", "new": "old"} {
		foreign, err := h.pairs[asked].client.Embed(
			t.Context(), root.Request{Inputs: []string{"vacation"}, Purpose: embedding.Query})
		if err != nil {
			t.Fatal(err)
		}
		if got, mixed := h.pairs[read].nearest(t.Context(), foreign.Embeddings[0]); mixed == nil {
			t.Fatalf("two models were compared: %q", got)
		}
	}
}

// localService counts words. The place of a word depends on the model, as in a real change.
type localService struct {
	mu     sync.Mutex
	refuse map[string]bool
}

func (s *localService) set(model string, refuse bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.refuse[model] = refuse
}

func (s *localService) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	var request struct {
		Model      string   `json:"model"`
		Input      []string `json:"input"`
		Dimensions int      `json:"dimensions"`
	}
	body, _ := io.ReadAll(r.Body)
	s.mu.Lock()
	defer s.mu.Unlock()
	if json.Unmarshal(body, &request) != nil || s.refuse[request.Model] {
		w.WriteHeader(http.StatusServiceUnavailable)
		return
	}
	var data []map[string]any
	for i, input := range request.Input {
		vector := make([]float32, request.Dimensions)
		words := strings.Fields(strings.ToLower(strings.Trim(input, ".")))
		for _, word := range words {
			sum := fnv.New32a()
			_, _ = io.WriteString(sum, request.Model+word)
			vector[sum.Sum32()%uint32(request.Dimensions)] += float32(1 / math.Sqrt(float64(len(words))))
		}
		data = append(data, map[string]any{"index": i, "embedding": vector})
	}
	_ = json.NewEncoder(w).Encode(map[string]any{
		"model": request.Model, "data": data, "usage": map[string]int{"total_tokens": len(body)},
	})
}
