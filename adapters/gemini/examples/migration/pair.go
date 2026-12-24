//go:build darwin || linux

package main

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http/httptrace"
	"path/filepath"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"google.golang.org/genai"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	client "github.com/skosovsky/ragy/adapters/gemini/dense"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/dense/persistent"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/lifecycle/filestore"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	oldModel  = "gemini-embedding-001"
	newModel  = "gemini-embedding-2"
	dimension = 768

	corpus      = "handbook"
	indexTarget = "dense"
	textVersion = "whole-text/v1"
	batchSize   = 2
	maxText     = 2000
	maxName     = 200
	maxBytes    = 16 << 20
	maxRecords  = 100
)

type meta struct {
	Title string `json:"title"`
	Group string `json:"group"`
}

type record = persistent.Record[meta]

// spending keeps known tokens apart from calls whose usage is unknown.
type spending struct {
	Calls, Documents, Questions int
	KnownTokens                 int64
	UnknownCalls                int
}

// encoder is one model with its own account.
type encoder struct {
	dense.Embedder

	mu    sync.Mutex
	stats spending
}

func (e *encoder) spent() spending {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.stats
}

func (e *encoder) encode(ctx context.Context, purpose embedding.Purpose, texts []string) ([]dense.Embedding, error) {
	// A refusal before the request is not a call.
	var sent atomic.Bool
	ctx = httptrace.WithClientTrace(ctx, &httptrace.ClientTrace{
		GotConn: func(httptrace.GotConnInfo) { sent.Store(true) },
	})
	result, err := e.Embed(ctx, dense.Request{Inputs: texts, Purpose: purpose})
	e.mu.Lock()
	defer e.mu.Unlock()
	if sent.Load() {
		e.stats.Calls++
		if !result.Usage.InputTokensKnown {
			e.stats.UnknownCalls++
		}
	}
	e.stats.KnownTokens += result.Usage.InputTokens
	if err != nil {
		return nil, err
	}
	if purpose == embedding.Query {
		e.stats.Questions += len(texts)
	} else {
		e.stats.Documents += len(texts)
	}
	return result.Embeddings, nil
}

// pair is one encoder with its own ledger of publications and its own index.
type pair struct {
	name     string
	encoder  *encoder
	ledger   *filestore.Store
	index    *persistent.Adapter[meta]
	executor *lifecycle.Executor[[]record]

	// work lets one caller follow the source. files guards the ledger, the index and position.
	work     sync.Mutex
	files    sync.RWMutex
	position int
	// vectors waits for its publication by the position of the change. work guards it.
	vectors map[int]dense.Embedding
}

func openPair(directory string, sdk *genai.Client, model string) (*pair, error) {
	c, err := client.New(client.Config{SDK: sdk, Space: embedding.Space{
		Model: model,
		// Google names no revision, so it stays unknown.
		ModelRevision: "unobserved",
		Configuration: textVersion,
		VectorSpace:   model + "/retrieval",
		Dimension:     dimension,
		Metric:        embedding.Cosine,
	}})
	if err != nil {
		return nil, err
	}
	p := &pair{name: model, encoder: &encoder{Embedder: c}, vectors: map[int]dense.Embedding{}}
	fields := filter.NewSchema()
	for _, name := range []string{"group", "title"} {
		if _, err = fields.String(name); err != nil {
			return nil, err
		}
	}
	schema, err := fields.Build()
	if err != nil {
		return nil, err
	}
	if p.ledger, err = filestore.New(filepath.Join(directory, "ledger"), maxBytes); err != nil {
		return nil, err
	}
	p.index, err = persistent.New(persistent.Config[meta]{
		Root: filepath.Join(directory, "index"), Namespace: corpus, Target: indexTarget, Store: p.ledger,
		Schema: schema, Space: c.Space(), CloneMeta: func(m meta) (meta, error) { return m, nil },
		MaxCatalogBytes: maxBytes, MaxPayloadBytes: maxBytes, MaxRecords: maxRecords, MaxScanRecords: maxRecords,
	})
	if err != nil {
		return nil, err
	}
	p.executor, err = lifecycle.NewExecutor(lifecycle.ExecutorConfig[[]record]{
		Now: time.Now, Store: p.ledger,
		ClonePayload: func(r []record) ([]record, error) { return slices.Clone(r), nil },
		ValidatePayload: func(m lifecycle.Manifest, r []record) error {
			if fingerprint(r) != m.Payload {
				return ragy.ErrInvalidArgument
			}
			return nil
		},
		Targets: []lifecycle.Registration[[]record]{{Name: indexTarget, Port: p.index}},
	})
	return p, err
}

func (p *pair) applied() int {
	p.files.RLock()
	defer p.files.RUnlock()
	return p.position
}

// catchUp brings the pair to the end of the source. Removals come first, then the other
// changed documents are encoded in batches. A repeat after a failure skips what is
// published already, and the position moves only at the end.
func (p *pair) catchUp(ctx context.Context, log []document) error {
	p.work.Lock()
	defer p.work.Unlock()
	snapshot, err := p.ledger.Load(ctx, corpus)
	if err != nil {
		return err
	}
	var rest []state
	for _, s := range latest(log) {
		switch published := publication(snapshot, s.Key); {
		case s.position <= p.applied(), !s.Deleted && published.Identity.Transformation == p.transformation(s.position):
		case !s.Deleted:
			rest = append(rest, s)
		case published.ID != "" && !published.Tombstone:
			if err = p.withdraw(ctx, s.Key, s.position); err != nil {
				return err
			}
		}
	}
	for batch := range slices.Chunk(rest, batchSize) {
		if err = p.encodeMissing(ctx, batch); err != nil {
			return err
		}
		for _, s := range batch {
			if err = p.publish(ctx, s, p.vectors[s.position]); err != nil {
				return err
			}
		}
	}
	clear(p.vectors)
	p.files.Lock()
	defer p.files.Unlock()
	p.position = max(p.position, len(log))
	return nil
}

// encodeMissing keeps the vectors until the whole catch-up is done. A repeat publishes the same
// vectors, because the service may give others for the same text.
func (p *pair) encodeMissing(ctx context.Context, batch []state) error {
	missing := slices.DeleteFunc(slices.Clone(batch), func(s state) bool {
		_, found := p.vectors[s.position]
		return found
	})
	if len(missing) == 0 {
		return nil
	}
	texts := make([]string, 0, len(missing))
	for _, s := range missing {
		texts = append(texts, s.Text)
	}
	vectors, err := p.encoder.encode(ctx, embedding.Document, texts)
	if err != nil {
		return err
	}
	for i, s := range missing {
		p.vectors[s.position] = vectors[i]
	}
	return nil
}

// transformation names one version of a document in this index.
func (p *pair) transformation(position int) string {
	return fingerprint(p.encoder.Space()) + "@" + strconv.Itoa(position)
}

func original(d document) source.Reference {
	return source.Reference{
		Namespace: corpus, Source: d.Key, Revision: fingerprint(d.Text), Transformation: textVersion,
		AccessFingerprint: fingerprint(d.Group), Artifact: d.Key, Representation: "text",
	}
}

func (p *pair) publish(ctx context.Context, s state, vector dense.Embedding) error {
	from := original(s.document)
	mapped, err := source.OriginalText(source.Locator{
		Reference: from, Kind: source.TextLocation, Span: source.ByteSpan{Start: 0, End: len(s.Text)},
	}, s.Text)
	if err != nil {
		return err
	}
	indexed := from
	indexed.Transformation, indexed.Representation = p.transformation(s.position), "dense-vector"
	records := []record{{Reference: indexed, SourceMapping: mapped, Value: dense.Record[meta]{
		ID: s.Key, Content: mapped.Text(), Meta: meta{Title: s.Title, Group: s.Group},
		Space: vector.Space, Vector: vector.Vector,
	}}}
	p.files.Lock()
	defer p.files.Unlock()
	snapshot, err := p.ledger.Load(ctx, corpus)
	if err != nil {
		return err
	}
	expected := publication(snapshot, s.Key).ID
	id := fingerprint([]string{"publish", indexed.Transformation, s.Key, fingerprint(records), expected})
	manifest, err := p.executor.Prepare(ctx, lifecycle.Manifest{
		ID: id, Key: id, Payload: fingerprint(records), ExpectedPublication: expected, State: lifecycle.Planned,
		Identity: lifecycle.Identity{
			Namespace: corpus, Source: s.Key, Revision: from.Revision, Content: from.Revision,
			Transformation: indexed.Transformation, Access: from.AccessFingerprint,
		},
		Targets: []lifecycle.Target{{
			Name: indexTarget, Required: true, State: lifecycle.TargetPending,
			Artifacts: []lifecycle.Artifact{{Reference: indexed, Supports: []source.Reference{from}}},
		}},
	})
	if err != nil {
		return err
	}
	// A repeat after an interrupted call first asks what has happened to the copy.
	if manifest.Targets[0].State == lifecycle.TargetUnknown {
		if manifest, err = p.executor.Reconcile(ctx, corpus, id, indexTarget); err != nil {
			return err
		}
	}
	if manifest.Targets[0].State != lifecycle.TargetReady {
		if _, err = p.executor.Stage(ctx, corpus, id, indexTarget, records); err != nil {
			return err
		}
	}
	_, err = p.executor.Publish(ctx, corpus, id)
	return err
}

func (p *pair) withdraw(ctx context.Context, key string, position int) error {
	p.files.Lock()
	defer p.files.Unlock()
	snapshot, err := p.ledger.Load(ctx, corpus)
	if err != nil {
		return err
	}
	published := publication(snapshot, key)
	id := fingerprint([]string{"withdraw", published.ID, strconv.Itoa(position)})
	if _, err = p.executor.Prepare(ctx, lifecycle.Manifest{
		ID: id, Key: id, Payload: id, Identity: published.Identity, ExpectedPublication: published.ID,
		Tombstone: true, State: lifecycle.Planned,
	}); err != nil {
		return err
	}
	_, err = p.executor.Publish(ctx, corpus, id)
	return err
}

func publication(snapshot lifecycle.Snapshot, key string) lifecycle.Manifest {
	for _, published := range snapshot.Publications {
		for _, manifest := range snapshot.Manifests {
			if published.Source == key && manifest.ID == published.Manifest {
				return manifest
			}
		}
	}
	return lifecycle.Manifest{}
}

// verify reads the whole index as every group does and compares it with the source.
func (p *pair) verify(ctx context.Context, log []document) error {
	expected := map[string][]string{}
	for _, d := range log {
		if d.Group != "" {
			expected[d.Group] = nil // a group that lost everything must see nothing
		}
	}
	for _, s := range latest(log) {
		if !s.Deleted {
			expected[s.Group] = append(expected[s.Group],
				fingerprint([]any{original(s.document), s.Text, meta{Title: s.Title, Group: s.Group}}))
		}
	}
	everything := dense.Embedding{Space: p.encoder.Space(), Vector: make([]float32, dimension)}
	everything.Vector[0] = 1
	for group, want := range expected {
		read, _, err := p.bind(ctx, group, func(context.Context, int) error { return nil })
		if err != nil {
			return err
		}
		found, err := p.nearest(ctx, read, everything, maxRecords)
		if err != nil {
			return err
		}
		got := make([]string, 0, len(want))
		for _, d := range found.Documents() {
			got = append(got, fingerprint([]any{d.SourceMapping.Fragments()[0].Location.Reference, d.Content, d.Meta}))
		}
		slices.SortFunc(got, cmp.Compare[string])
		slices.SortFunc(want, cmp.Compare[string])
		if !slices.Equal(got, want) {
			return fmt.Errorf(
				"%w: %s has %d documents of %q, the source has %d",
				errIndex,
				p.name,
				len(got),
				group,
				len(want),
			)
		}
	}
	return nil
}

func (p *pair) nearest(
	ctx context.Context, read access.Binding, query dense.Embedding, limit int,
) (retrieval.ResultSet[meta], error) {
	p.files.RLock()
	defer p.files.RUnlock()
	found, err := p.index.Retrieve(ctx, retrieval.Query[persistent.Intent]{
		Read: read, Intent: persistent.Intent{Embedding: query}, Options: retrieval.RetrieveOptions{TopK: limit},
	})
	if err != nil {
		return retrieval.NewResultSet[meta](nil, nil), err
	}
	return found, nil
}

func fingerprint(value any) string {
	encoded, err := json.Marshal(value)
	if err != nil {
		panic(err) // only plain structures of this package
	}
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}
