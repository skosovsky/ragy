//go:build darwin || linux

package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/adapters/voyage/contextual"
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
	model       = "voyage-context-4"
	corpus      = "reports"
	indexTarget = "dense"
	rowsVersion = "title-and-rows/v1"
	titleKey    = "title"
	dimension   = 256
	maxBytes    = 16 << 20
	maxRecords  = 1000
	readLife    = time.Minute
)

// errBehind closes a group until its present contexts are published.
var errBehind = errors.New("the index is behind the source, run update again")

// report is one table. Groups lists who may see a row. Who sees a row sees the title too.
type report struct {
	Name, Title string
	Rows        []row
}

type row struct {
	Key, Text string
	Groups    []string
}

// scoped is the context of one group: the title and the rows that this group may see.
type scoped struct {
	name, report, access string
	group                contextual.Group
	fingerprint          string
}

type meta struct {
	Report string `json:"report"`
	Title  string `json:"title"`
	Group  string `json:"group"`
}

// line is a found row with the title that gives its place and units.
type line struct{ Report, Title, Row string }

type record = persistent.Record[meta]

type host struct {
	client   *contextual.Client
	ledger   *filestore.Store
	index    *persistent.Adapter[meta]
	executor *lifecycle.Executor[[]record]

	// source guards reports, the present contexts of every report. Every check of a read
	// looks at them.
	source  sync.RWMutex
	reports map[string][]scoped

	// files keeps searches in the index apart from writes. The lock of the index does not wait:
	// a write next to a search would fail.
	files sync.RWMutex

	// work lets one caller follow the source. It guards vectors, which wait for publication.
	work    sync.Mutex
	vectors map[string]contextual.EmbeddedGroup
}

func newHost(directory string, client *contextual.Client) (*host, error) {
	fields := filter.NewSchema()
	for _, name := range []string{"group", "report", "title"} {
		if _, err := fields.String(name); err != nil {
			return nil, err
		}
	}
	schema, err := fields.Build()
	if err != nil {
		return nil, err
	}
	h := &host{client: client, reports: map[string][]scoped{}, vectors: map[string]contextual.EmbeddedGroup{}}
	if h.ledger, err = filestore.New(filepath.Join(directory, "ledger"), maxBytes); err != nil {
		return nil, err
	}
	h.index, err = persistent.New(persistent.Config[meta]{
		Root: filepath.Join(directory, "index"), Namespace: corpus, Target: indexTarget, Store: h.ledger,
		Schema: schema, Space: client.Space(), CloneMeta: func(m meta) (meta, error) { return m, nil },
		MaxCatalogBytes: maxBytes, MaxPayloadBytes: maxBytes, MaxRecords: maxRecords, MaxScanRecords: maxRecords,
	})
	if err != nil {
		return nil, err
	}
	h.executor, err = lifecycle.NewExecutor(lifecycle.ExecutorConfig[[]record]{
		Now: time.Now, Store: h.ledger,
		ClonePayload: func(r []record) ([]record, error) { return slices.Clone(r), nil },
		ValidatePayload: func(m lifecycle.Manifest, r []record) error {
			if fingerprint(r) != m.Payload {
				return ragy.ErrInvalidArgument
			}
			return nil
		},
		Targets: []lifecycle.Registration[[]record]{{Name: indexTarget, Port: h.index}},
	})
	return h, err
}

// replace changes a report in the source. A report without rows is removed. From this moment
// a group whose context has changed reads nothing until update.
func (h *host) replace(r report) error {
	contexts, err := h.contexts(r)
	if err != nil {
		return err
	}
	h.source.Lock()
	defer h.source.Unlock()
	h.reports[r.Name] = contexts
	return nil
}

// contexts builds one context for every group that sees a row. The revision depends only on
// the visible part, so a change of a hidden row neither shows nor costs anything here.
func (h *host) contexts(r report) ([]scoped, error) {
	visible := map[string][]row{}
	for _, item := range r.Rows {
		for _, group := range item.Groups {
			if len(visible[group]) == 0 {
				visible[group] = []row{{Key: titleKey, Text: r.Title}}
			}
			visible[group] = append(visible[group], item)
		}
	}
	var out []scoped
	for _, group := range slices.Sorted(maps.Keys(visible)) {
		content := make([]string, 0, 2*len(visible[group]))
		for _, item := range visible[group] {
			content = append(content, item.Key, item.Text)
		}
		next := scoped{name: fingerprint([]string{r.Name, group}), report: r.Name, access: group}
		for _, item := range visible[group] {
			next.group.Chunks = append(next.group.Chunks, contextual.Chunk{Text: item.Text, Reference: source.Reference{
				Namespace: corpus, Source: next.name, Revision: fingerprint(content), Transformation: rowsVersion,
				AccessFingerprint: fingerprint(group), Artifact: item.Key, Representation: "text",
			}})
		}
		var err error
		if next.fingerprint, err = h.client.Fingerprint(next.group); err != nil {
			return nil, err
		}
		out = append(out, next)
	}
	return out, nil
}

// expected returns the present contexts of every report in a fixed order.
func (h *host) expected() [][]scoped {
	h.source.RLock()
	defer h.source.RUnlock()
	var out [][]scoped
	for _, name := range slices.Sorted(maps.Keys(h.reports)) {
		out = append(out, slices.Clone(h.reports[name]))
	}
	return out
}

// update publishes the present contexts. Lost contexts are withdrawn first. The changed contexts
// of one report are encoded in one request, whole, and each is published in one operation.
// After a failure the earlier publication stays, and a repeat goes on.
func (h *host) update(ctx context.Context) error {
	h.work.Lock()
	defer h.work.Unlock()
	reports := h.expected()
	snapshot, err := h.ledger.Load(ctx, corpus)
	if err != nil {
		return err
	}
	published := latest(snapshot)
	present := map[string]bool{}
	for _, contexts := range reports {
		for _, c := range contexts {
			present[c.name], present[c.fingerprint] = true, true
		}
	}
	maps.DeleteFunc(h.vectors, func(key string, _ contextual.EmbeddedGroup) bool { return !present[key] })
	for name, manifest := range published {
		if !present[name] && !manifest.Tombstone {
			if err = h.withdraw(ctx, manifest); err != nil {
				return err
			}
		}
	}
	for _, contexts := range reports {
		changed := slices.DeleteFunc(contexts, func(c scoped) bool {
			earlier := published[c.name]
			return !earlier.Tombstone && contextOf(earlier.Identity.Transformation) == c.fingerprint
		})
		if err = h.encode(ctx, changed); err != nil {
			return err
		}
		for _, c := range changed {
			if err = h.publish(ctx, c, published[c.name].ID); err != nil {
				return err
			}
		}
	}
	clear(h.vectors)
	return nil
}

// encode asks the service only for contexts that have no vectors yet.
func (h *host) encode(ctx context.Context, contexts []scoped) error {
	var missing []contextual.Group
	for _, c := range contexts {
		if _, found := h.vectors[c.fingerprint]; !found {
			missing = append(missing, c.group)
		}
	}
	if len(missing) == 0 {
		return nil
	}
	result, err := h.client.EmbedGroups(ctx, missing)
	if err != nil {
		return err
	}
	for _, group := range result.Groups {
		h.vectors[group.Fingerprint] = group
	}
	return nil
}

func (h *host) publish(ctx context.Context, c scoped, earlier string) error {
	// The operation makes every copy unique: the same context may return after another one,
	// and the service may give other numbers for it.
	transformation := c.fingerprint + "@" + fingerprint([]any{earlier, h.vectors[c.fingerprint]})
	title := c.group.Chunks[0]
	var records []record
	var artifacts []lifecycle.Artifact
	// The title is only a neighbour: it is part of every vector and of every found line.
	for i, chunk := range c.group.Chunks[1:] {
		mapped, err := source.OriginalText(source.Locator{
			Reference: chunk.Reference, Kind: source.TextLocation,
			Span: source.ByteSpan{Start: 0, End: len(chunk.Text)},
		}, chunk.Text)
		if err != nil {
			return err
		}
		indexed := chunk.Reference
		indexed.Transformation, indexed.Representation = transformation, "dense-vector"
		vector := h.vectors[c.fingerprint].Chunks[i+1].Embedding
		records = append(records, record{Reference: indexed, SourceMapping: mapped, Value: dense.Record[meta]{
			ID: chunk.Reference.Artifact, Content: mapped.Text(),
			Meta:  meta{Report: c.report, Title: title.Text, Group: c.access},
			Space: vector.Space, Vector: vector.Vector,
		}})
		artifacts = append(artifacts, lifecycle.Artifact{
			Reference: indexed, Supports: []source.Reference{chunk.Reference, title.Reference},
		})
	}
	h.files.Lock()
	defer h.files.Unlock()
	id := fingerprint([]string{"publish", transformation, fingerprint(records)})
	first := title.Reference
	manifest, err := h.executor.Prepare(ctx, lifecycle.Manifest{
		ID: id, Key: id, Payload: fingerprint(records), ExpectedPublication: earlier, State: lifecycle.Planned,
		Identity: lifecycle.Identity{
			Namespace: corpus, Source: first.Source, Revision: first.Revision, Content: first.Revision,
			Transformation: transformation, Access: first.AccessFingerprint,
		},
		Targets: []lifecycle.Target{{
			Name: indexTarget, Required: true, State: lifecycle.TargetPending, Artifacts: artifacts,
		}},
	})
	if err != nil {
		return err
	}
	// A repeat after an interrupted call first asks what has happened to the copy.
	if manifest.Targets[0].State == lifecycle.TargetUnknown {
		if manifest, err = h.executor.Reconcile(ctx, corpus, id, indexTarget); err != nil {
			return err
		}
	}
	if manifest.Targets[0].State != lifecycle.TargetReady {
		if _, err = h.executor.Stage(ctx, corpus, id, indexTarget, records); err != nil {
			return err
		}
	}
	_, err = h.executor.Publish(ctx, corpus, id)
	return err
}

func (h *host) withdraw(ctx context.Context, published lifecycle.Manifest) error {
	h.files.Lock()
	defer h.files.Unlock()
	id := fingerprint([]string{"withdraw", published.ID})
	if _, err := h.executor.Prepare(ctx, lifecycle.Manifest{
		ID: id, Key: id, Payload: id, Identity: published.Identity, ExpectedPublication: published.ID,
		Tombstone: true, State: lifecycle.Planned,
	}); err != nil {
		return err
	}
	_, err := h.executor.Publish(ctx, corpus, id)
	return err
}

// contextOf returns the fingerprint of the context without the operation.
func contextOf(transformation string) string {
	name, _, _ := strings.Cut(transformation, "@")
	return name
}

// latest returns the last publication of every context, withdrawals too.
func latest(snapshot lifecycle.Snapshot) map[string]lifecycle.Manifest {
	out := map[string]lifecycle.Manifest{}
	for _, published := range snapshot.Publications {
		for _, manifest := range snapshot.Manifests {
			if manifest.ID == published.Manifest {
				out[published.Source] = manifest
			}
		}
	}
	return out
}

// versions names the present contexts of one group. It changes with any visible chunk.
func (h *host) versions(group string) map[string]string {
	out := map[string]string{}
	for _, c := range slices.Concat(h.expected()...) {
		if c.access == group {
			out[c.name] = c.fingerprint
		}
	}
	return out
}

// open pins the publications for one group. The read is valid while the source has the same
// contexts: an edit or a lost right closes it at the next check.
func (h *host) open(ctx context.Context, group string) (access.Binding, error) {
	var none access.Binding
	want := h.versions(group)
	publication, err := lifecycle.CapturePublication(ctx, h.ledger, corpus, []string{indexTarget})
	if err != nil {
		return none, err
	}
	pinned := map[string]string{}
	for _, target := range publication.Targets() {
		if target.AccessFingerprint == fingerprint(group) {
			pinned[target.Source] = contextOf(target.Transformation)
		}
	}
	if !maps.Equal(pinned, want) {
		return none, errBehind
	}
	schema := h.index.Schema()
	field, err := schema.StringField("group")
	if err != nil {
		return none, err
	}
	builder, err := filter.NewBuilder(schema)
	if err != nil {
		return none, err
	}
	mandatory, err := filter.Eq(builder, field, group).Build()
	if err != nil {
		return none, err
	}
	now := time.Now()
	return access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity: "group/" + group, PolicyEpoch: 1, IssuedAt: now, ExpiresAt: now.Add(readLife),
		},
		Schema: schema, Mandatory: mandatory, Publication: publication, Now: time.Now,
		Authority: access.AuthorityFunc(func(ctx context.Context, _ access.Snapshot) error {
			if !maps.Equal(h.versions(group), want) {
				return errBehind
			}
			return ctx.Err()
		}),
	})
}

// find encodes the question alone and returns the nearest rows with their titles.
func (h *host) find(ctx context.Context, read access.Binding, question string, limit int) ([]line, error) {
	if err := read.Check(ctx); err != nil {
		return nil, err
	}
	encoded, err := h.client.EmbedQueries(ctx, []string{question})
	if err != nil {
		return nil, err
	}
	h.files.RLock()
	defer h.files.RUnlock()
	found, err := h.index.Retrieve(ctx, retrieval.Query[persistent.Intent]{
		Read: read, Intent: persistent.Intent{Embedding: encoded.Embeddings[0]},
		Options: retrieval.RetrieveOptions{TopK: limit},
	})
	if err != nil {
		return nil, err
	}
	var out []line
	for _, d := range found.Documents() {
		out = append(out, line{Report: d.Meta.Report, Title: d.Meta.Title, Row: d.Content})
	}
	if err = read.Check(ctx); err != nil {
		return nil, err
	}
	return out, nil
}

func newClient(key, address string) (*contextual.Client, error) {
	return contextual.New(contextual.Config{APIKey: key, BaseURL: address, Space: embedding.Space{
		Model: model,
		// Voyage names no revision, so it stays unknown.
		ModelRevision: "unobserved", Configuration: rowsVersion, VectorSpace: model,
		Dimension: dimension, Metric: embedding.Cosine,
	}})
}

func fingerprint(value any) string {
	encoded, err := json.Marshal(value)
	if err != nil {
		panic(err) // only plain structures of this package
	}
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}
