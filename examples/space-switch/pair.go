//go:build darwin || linux

package spaceswitch

import (
	"cmp"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/dense/persistent"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/lifecycle/filestore"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

type groupMeta struct {
	Group string `json:"group"`
}

type record = persistent.Record[groupMeta]

// pairSettings bind the files of a pair to one encoder profile and one text division.
type pairSettings struct {
	Space dense.Space `json:"space"`
	Text  string      `json:"text"`
}

// pair is one encoder with its own ledger and its own index.
type pair struct {
	directory, indexRoot string
	encoder              dense.Embedder
	space                dense.Space
	profile              string
	ledger               lifecycle.Store
	index                *persistent.Adapter[groupMeta]
	executor             *lifecycle.Executor[[]record]
	journal              *journal

	// applying lets one caller follow the journal and can be awaited with a deadline.
	// files guards the ledger and the index.
	applying gate
	// retired needs applying. A caller may have found the pair before its retirement.
	retired  bool
	files    sync.RWMutex
	state    sync.Mutex
	position mark
	stats    spending
	lastRun  time.Duration
	entries  int
	readers  int // guarded by the host
}

func profileOf(space dense.Space) string {
	encoded, _ := json.Marshal(pairSettings{Space: space, Text: textVersion})
	return digest(string(encoded))
}

func openPair(directory string, encoder dense.Embedder, j *journal, entries int) (*pair, error) {
	space := encoder.Space()
	if err := space.Validate(); err != nil {
		return nil, err
	}
	p := &pair{directory: directory, encoder: encoder, space: space, profile: profileOf(space), journal: j,
		applying: newGate(), entries: entries}
	if err := p.openSettings(); err != nil {
		return nil, err
	}
	schema, err := groupSchema()
	if err != nil {
		return nil, err
	}
	if p.ledger, err = filestore.New(filepath.Join(directory, "ledger"), maxLedgerBytes); err != nil {
		return nil, err
	}
	parent := filepath.Join(directory, "index")
	p.index, err = persistent.New(persistent.Config[groupMeta]{
		Root: parent, Namespace: corpus, Target: indexTarget, Store: p.ledger, Schema: schema, Space: space,
		CloneMeta:       func(m groupMeta) (groupMeta, error) { return m, nil },
		MaxCatalogBytes: maxRecordBytes, MaxPayloadBytes: maxRecordBytes,
		MaxRecords: entries, MaxScanRecords: entries,
	})
	if err != nil {
		return nil, err
	}
	folders, err := os.ReadDir(parent)
	if err != nil {
		return nil, err
	}
	if len(folders) != 1 {
		return nil, ragy.ErrProtocol
	}
	p.indexRoot = filepath.Join(parent, folders[0].Name())
	p.executor, err = newExecutor(p.ledger, p.index)
	return p, err
}

func newExecutor(
	ledger lifecycle.Store, target lifecycle.StagePort[[]record],
) (*lifecycle.Executor[[]record], error) {
	return lifecycle.NewExecutor(lifecycle.ExecutorConfig[[]record]{
		Now: time.Now, Store: ledger, ClonePayload: cloneRecords, ValidatePayload: samePayload,
		Targets: []lifecycle.Registration[[]record]{{Name: indexTarget, Port: target}},
	})
}

func groupSchema() (filter.Schema, error) {
	fields := filter.NewSchema()
	if _, err := fields.String("group"); err != nil {
		return filter.Schema{}, err
	}
	return fields.Build()
}

// openSettings refuses files of another profile before any encoding.
func (p *pair) openSettings() error {
	settings := pairSettings{Space: p.space, Text: textVersion}
	name := filepath.Join(p.directory, "pair.json")
	found, err := exists(name)
	if err != nil {
		return err
	}
	if !found {
		if found, err = exists(filepath.Join(p.directory, "ledger")); err != nil || found {
			return errors.Join(err, ragy.ErrProtocol)
		}
		return p.create(name, settings)
	}
	var saved pairSettings
	if err = readJSON(name, &saved); err != nil {
		return err
	}
	if saved != settings {
		return fmt.Errorf("%w: the pair belongs to another encoder profile", ragy.ErrInvalidArgument)
	}
	if err = readJSON(filepath.Join(p.directory, "spent.json"), &p.stats); err != nil {
		return err
	}
	if err = readJSON(filepath.Join(p.directory, "position.json"), &p.position); err != nil {
		return err
	}
	if !p.journal.contains(p.position) {
		return ragy.ErrProtocol
	}
	return nil
}

// create writes the settings last, so an interrupted creation can be repeated.
func (p *pair) create(name string, settings pairSettings) error {
	if err := os.MkdirAll(p.directory, privateFolder); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(p.directory, "spent.json"), spending{}); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(p.directory, "position.json"), mark{}); err != nil {
		return err
	}
	return writeJSON(name, settings)
}

func (p *pair) applied() mark {
	p.state.Lock()
	defer p.state.Unlock()
	return p.position
}

func (p *pair) at() int64 { return p.applied().Position }

func (p *pair) spent() spending {
	p.state.Lock()
	defer p.state.Unlock()
	return p.stats
}

func (p *pair) ran() time.Duration {
	p.state.Lock()
	defer p.state.Unlock()
	return p.lastRun
}

func (p *pair) size() (int64, error) {
	var total int64
	for _, part := range []string{p.indexRoot, filepath.Join(p.directory, "ledger")} {
		if err := filepath.WalkDir(part, func(_ string, e fs.DirEntry, err error) error {
			if err != nil || !e.Type().IsRegular() {
				return err
			}
			info, err := e.Info()
			if err == nil {
				total += info.Size()
			}
			return err
		}); err != nil {
			return 0, err
		}
	}
	return total, nil
}

// hold takes applying of a pair that is not retired.
func (p *pair) hold(ctx context.Context) error {
	if err := p.applying.hold(ctx); err != nil {
		return err
	}
	if p.retired {
		p.applying.release()
		return errRetired
	}
	return nil
}

// follow applies the journal up to its present head. The position moves only after every
// change, and a repeat encodes only what is not published yet.
func (p *pair) follow(ctx context.Context) error {
	if err := p.hold(ctx); err != nil {
		return err
	}
	defer p.applying.release()
	started, target := time.Now(), p.journal.head()
	snapshot, err := p.ledger.Load(ctx, corpus)
	if err != nil {
		return err
	}
	if err = p.known(snapshot, p.at()); err != nil {
		return err
	}
	for _, c := range shrinkingFirst(snapshot, p.journal.between(p.at(), target.Position)) {
		if err := p.apply(ctx, c); err != nil {
			return err
		}
	}
	if target != p.applied() {
		if err := writeJSON(filepath.Join(p.directory, "position.json"), target); err != nil {
			return err
		}
	}
	p.state.Lock()
	defer p.state.Unlock()
	p.position, p.lastRun = target, time.Since(started)
	return p.forget()
}

// forget removes saved vectors: every change up to the position is published.
func (p *pair) forget() error {
	folder := filepath.Join(p.directory, "pending")
	files, err := os.ReadDir(folder)
	if errors.Is(err, fs.ErrNotExist) {
		return nil // no change needed vectors
	}
	for _, file := range files {
		err = errors.Join(err, os.Remove(filepath.Join(folder, file.Name())))
	}
	return err
}

// shrinkingFirst orders changes of different documents by the paragraphs that they add. A
// catch-up that stops anywhere then holds no more than before it or after it.
func shrinkingFirst(snapshot lifecycle.Snapshot, changes []change) []change {
	added := map[string]int{}
	for _, c := range changes {
		added[c.Document.Key] = len(paragraphs(c.Document.Text))
		if active := published(snapshot, c.Document.Key); !active.Tombstone && len(active.Targets) > 0 {
			added[c.Document.Key] -= len(active.Targets[0].Artifacts)
		}
	}
	slices.SortStableFunc(changes, func(a, b change) int {
		return cmp.Compare(added[a.Document.Key], added[b.Document.Key])
	})
	return changes
}

func (p *pair) apply(ctx context.Context, c change) error {
	snapshot, err := p.ledger.Load(ctx, corpus)
	if err != nil {
		return err
	}
	active := published(snapshot, c.Document.Key)
	live := active.ID != "" && !active.Tombstone
	if c.Document.Deleted {
		if !live {
			return ctx.Err()
		}
		return p.withdraw(ctx, active, c.Position)
	}
	if live && active.Identity.Transformation == p.transformation(c.Position) {
		return ctx.Err()
	}
	vectors, err := p.vectorsOf(ctx, c)
	if err != nil {
		return err
	}
	records, err := p.recordsOf(c, vectors)
	if err != nil {
		return err
	}
	plan, err := p.plan(c, active.ID, records)
	if err != nil {
		return err
	}
	return p.publish(ctx, plan, records)
}

// transformation names one copy: the same text at another position is another copy.
func (p *pair) transformation(position int64) string {
	return p.profile + "@" + strconv.FormatInt(position, 10)
}

// pending keeps the vectors of one change until the position passes it. An unfinished
// operation can only continue with the payload it began with, and the vectors are already
// paid. Several changes may be unfinished, so each has its own file.
type pending struct {
	Copy    string      `json:"copy"`
	Vectors [][]float32 `json:"vectors"`
	Sum     string      `json:"sum"`
}

func pendingOf(name string, vectors [][]float32) (pending, error) {
	encoded, err := json.Marshal(vectors)
	return pending{Copy: name, Vectors: vectors, Sum: digest(name, string(encoded))}, err
}

// vectorsOf takes the saved vectors of the same change or asks the encoder of this pair.
// Vectors of another pair are never taken.
func (p *pair) vectorsOf(ctx context.Context, c change) ([][]float32, error) {
	name := digest(c.Document.Key, p.transformation(c.Position))
	file := filepath.Join(p.directory, "pending", name+".json")
	found, err := exists(file)
	if err != nil {
		return nil, err
	}
	if found {
		var saved pending
		if err = readJSON(file, &saved); err != nil {
			return nil, err
		}
		expected, sumErr := pendingOf(saved.Copy, saved.Vectors)
		if sumErr != nil || saved.Copy != name || saved.Sum != expected.Sum {
			return nil, ragy.ErrProtocol
		}
		return saved.Vectors, ctx.Err()
	}
	vectors, err := p.encode(ctx, c)
	if err != nil {
		return nil, err
	}
	next, err := pendingOf(name, vectors)
	if err != nil {
		return nil, err
	}
	if err = os.MkdirAll(filepath.Dir(file), privateFolder); err != nil {
		return nil, err
	}
	return vectors, writeJSON(file, next)
}

func (p *pair) encode(ctx context.Context, c change) ([][]float32, error) {
	var texts []string
	for _, span := range paragraphs(c.Document.Text) {
		texts = append(texts, c.Document.Text[span.Start:span.End])
	}
	if err := p.account(func(s *spending) { s.Calls++; s.UnknownTokenCalls++; s.UnknownBillCalls++ }); err != nil {
		return nil, err
	}
	encoded, usage, err := encodeTexts(ctx, p.encoder, embedding.Document, texts)
	counted := p.account(func(s *spending) {
		s.observe(usage)
		if err == nil {
			s.Documents++
			s.Vectors += len(encoded)
		}
	})
	if err = errors.Join(err, counted); err != nil {
		return nil, err
	}
	var vectors [][]float32
	for _, e := range encoded {
		vectors = append(vectors, e.Vector)
	}
	return vectors, nil
}

func (p *pair) recordsOf(c change, vectors [][]float32) ([]record, error) {
	parts := paragraphs(c.Document.Text)
	if len(vectors) != len(parts) {
		return nil, ragy.ErrProtocol
	}
	var out []record
	original := originalOf(c.Document)
	for i, span := range parts {
		mapped, mapErr := source.OriginalText(
			source.Locator{Reference: original, Kind: source.TextLocation, Span: span}, c.Document.Text)
		if mapErr != nil {
			return nil, mapErr
		}
		indexed := original
		indexed.Transformation, indexed.Representation = p.transformation(c.Position), "dense-vector"
		indexed.Artifact = "paragraph-" + strconv.Itoa(i)
		out = append(out, record{Reference: indexed, SourceMapping: mapped, Value: dense.Record[groupMeta]{
			ID: indexed.Artifact, Content: mapped.Text(), Meta: groupMeta{Group: c.Document.Group},
			Space: p.space, Vector: vectors[i],
		}})
	}
	return out, nil
}

func (p *pair) account(change func(*spending)) error {
	p.state.Lock()
	defer p.state.Unlock()
	next := p.stats
	change(&next)
	if err := writeJSON(filepath.Join(p.directory, "spent.json"), next); err != nil {
		return err
	}
	p.stats = next
	return nil
}

// encodeTexts checks the answer of the encoder. A wrong one gives no vector at all.
func encodeTexts(
	ctx context.Context, encoder dense.Embedder, purpose embedding.Purpose, texts []string,
) ([]dense.Embedding, embedding.Usage, error) {
	result, err := encoder.Embed(ctx, dense.Request{Inputs: texts, Purpose: purpose})
	if err != nil {
		return nil, result.Usage, err
	}
	if len(result.Embeddings) != len(texts) {
		return nil, result.Usage, ragy.ErrProtocol
	}
	for _, e := range result.Embeddings {
		if e.Space != encoder.Space() || e.Validate() != nil {
			return nil, result.Usage, ragy.ErrProtocol
		}
	}
	return result.Embeddings, result.Usage, nil
}

// originalOf is the same for every pair, so results and quotes of two pairs compare.
func originalOf(d document) source.Reference {
	return source.Reference{
		Namespace: corpus, Source: d.Key, Revision: digest(d.Text), Transformation: textVersion,
		AccessFingerprint: digest(d.Group), Artifact: "document", Representation: "text",
	}
}

func paragraphs(text string) []source.ByteSpan {
	var out []source.ByteSpan
	start := 0
	for part := range strings.SplitSeq(text, "\n\n") {
		if trimmed := strings.TrimSpace(part); trimmed != "" {
			from := start + strings.Index(part, trimmed)
			out = append(out, source.ByteSpan{Start: from, End: from + len(trimmed)})
		}
		start += len(part) + len("\n\n")
	}
	return out
}

func (p *pair) plan(c change, expected string, records []record) (lifecycle.Manifest, error) {
	payload, err := payloadDigest(records)
	if err != nil {
		return lifecycle.Manifest{}, err
	}
	original := originalOf(c.Document)
	var artifacts []lifecycle.Artifact
	for _, r := range records {
		artifacts = append(artifacts, lifecycle.Artifact{
			Reference: r.Reference, Supports: []source.Reference{original},
		})
	}
	transformation := p.transformation(c.Position)
	id := digest("publish", original.Source, transformation, payload, expected)
	return lifecycle.Manifest{
		ID: id, Key: id, Payload: payload, ExpectedPublication: expected, State: lifecycle.Planned,
		Identity: lifecycle.Identity{
			Namespace: corpus, Source: original.Source, Revision: original.Revision, Content: original.Revision,
			Transformation: transformation, Access: original.AccessFingerprint,
		},
		Targets: []lifecycle.Target{{
			Name: indexTarget, Required: true, State: lifecycle.TargetPending, Artifacts: artifacts,
		}},
	}, nil
}

func (p *pair) publish(ctx context.Context, plan lifecycle.Manifest, records []record) error {
	p.files.Lock()
	defer p.files.Unlock()
	return full(p.publishLocked(ctx, plan, records))
}

// full names an exhausted ledger the way an exhausted index is named.
func full(err error) error {
	if errors.Is(err, lifecycle.ErrCapacity) {
		return errors.Join(errFull, err)
	}
	return err
}

func (p *pair) publishLocked(ctx context.Context, plan lifecycle.Manifest, records []record) error {
	if err := p.room(recordFolder(plan.ID)); err != nil {
		return err
	}
	manifest, err := p.executor.Prepare(ctx, plan)
	if err != nil {
		return err
	}
	if manifest.Targets[0].State == lifecycle.TargetUnknown {
		if manifest, err = p.executor.Reconcile(ctx, corpus, plan.ID, indexTarget); err != nil {
			return err
		}
	}
	if manifest.Targets[0].State != lifecycle.TargetReady {
		if _, err = p.executor.Stage(ctx, corpus, plan.ID, indexTarget, records); err != nil {
			return err
		}
	}
	_, err = p.executor.Publish(ctx, corpus, plan.ID)
	return err
}

// room refuses one more copy in a full index. A copy that is already there may be finished.
func (p *pair) room(name string) error {
	entries, err := os.ReadDir(p.indexRoot)
	if err != nil {
		return err
	}
	copies := 0
	for _, e := range entries {
		if strings.TrimPrefix(e.Name(), stagePrefix) == name {
			return nil
		}
		if e.IsDir() {
			copies++
		}
	}
	if copies >= p.entries {
		return errFull
	}
	return nil
}

func (p *pair) withdraw(ctx context.Context, active lifecycle.Manifest, position int64) error {
	p.files.Lock()
	defer p.files.Unlock()
	id := digest("withdraw", active.ID, strconv.FormatInt(position, 10))
	if _, err := p.executor.Prepare(ctx, lifecycle.Manifest{
		ID: id, Key: id, Payload: id, Identity: active.Identity, ExpectedPublication: active.ID,
		Tombstone: true, State: lifecycle.Planned,
	}); err != nil {
		return full(err)
	}
	_, err := p.executor.Publish(ctx, corpus, id)
	return full(err)
}

func published(snapshot lifecycle.Snapshot, key string) lifecycle.Manifest {
	for _, publication := range snapshot.Publications {
		if publication.Source != key {
			continue
		}
		for _, manifest := range snapshot.Manifests {
			if manifest.ID == publication.Manifest {
				return manifest
			}
		}
	}
	return lifecycle.Manifest{}
}

// verify compares the ledger and the real index with the journal at the position of the
// pair: every document, its rights, profile and number of vectors, and nothing else.
func (p *pair) verify(ctx context.Context) error {
	if err := p.hold(ctx); err != nil {
		return err
	}
	defer p.applying.release()
	p.files.RLock()
	defer p.files.RUnlock()
	snapshot, err := p.ledger.Load(ctx, corpus)
	if err != nil {
		return err
	}
	input := lifecycle.Inventory{
		Namespace: corpus, Kind: lifecycle.CompleteInventory, Coverage: lifecycle.FullInventory,
		Watermark: p.applied().Sum + "@", Targets: []string{indexTarget},
	}
	included, sources := map[string]bool{}, map[string]bool{}
	for _, c := range p.journal.between(0, p.at()) {
		active := published(snapshot, c.Document.Key)
		if !p.shows(active, c) {
			return fmt.Errorf("%w: a document has another state", errIndex)
		}
		sources[c.Document.Key] = true
		if c.Document.Deleted {
			continue
		}
		input.Manifests = append(input.Manifests, active)
		included[recordFolder(active.ID)] = true
	}
	for _, publication := range snapshot.Publications {
		if !sources[publication.Source] && !published(snapshot, publication.Source).Tombstone {
			return fmt.Errorf("%w: a document is published beyond the position", errIndex)
		}
	}
	if err = p.listOthers(&input, snapshot, included); err != nil {
		return err
	}
	verifier, err := lifecycle.NewFencedInventoryVerifier(
		map[string]lifecycle.InventoryObserver{indexTarget: p.index})
	if err != nil {
		return err
	}
	if _, err = verifier.VerifyInventory(ctx, input); err != nil {
		return errors.Join(errIndex, err)
	}
	if err = p.readAll(ctx); err != nil {
		return errors.Join(errIndex, err)
	}
	return nil
}

// shows tells whether the publication is exactly the state after the change.
func (p *pair) shows(active lifecycle.Manifest, c change) bool {
	live := active.ID != "" && !active.Tombstone
	if c.Document.Deleted || !live {
		return live != c.Document.Deleted
	}
	original := originalOf(c.Document)
	return active.Identity.Revision == original.Revision && active.Identity.Access == original.AccessFingerprint &&
		active.Identity.Transformation == p.transformation(c.Position) &&
		len(active.Targets) == 1 && active.Targets[0].State == lifecycle.TargetReady &&
		len(active.Targets[0].Artifacts) == len(paragraphs(c.Document.Text))
}

// known refuses a ledger that lost a publication up to the position or holds one that no
// change explains. An interrupted catch-up may already show later changes.
func (p *pair) known(snapshot lifecycle.Snapshot, at int64) error {
	for _, c := range p.journal.between(0, at) {
		active := published(snapshot, c.Document.Key)
		shown := func(later change) bool { return p.shows(active, later) }
		if !shown(c) && !slices.ContainsFunc(p.journal.later(c), shown) {
			return fmt.Errorf("%w: a publication is lost", errIndex)
		}
	}
	for _, publication := range snapshot.Publications {
		active := published(snapshot, publication.Source)
		if !active.Tombstone && !slices.ContainsFunc(p.journal.of(publication.Source), func(c change) bool {
			return p.shows(active, c)
		}) {
			return fmt.Errorf("%w: a publication unknown to the journal", errIndex)
		}
	}
	return nil
}

// readAll reads the index the way readers do, once for every group. The rights in the
// index files decide who gets a paragraph, and the inventory does not compare them.
func (p *pair) readAll(ctx context.Context) error {
	expected := map[string][]string{}
	for _, c := range p.journal.between(0, p.at()) {
		original := originalOf(c.Document)
		for _, span := range paragraphs(c.Document.Text) {
			expected[c.Document.Group] = append(expected[c.Document.Group], digest(original.Source, original.Revision,
				strconv.Itoa(span.Start), c.Document.Group, c.Document.Text[span.Start:span.End]))
		}
	}
	everything := dense.Embedding{Space: p.space, Vector: make([]float32, p.space.Dimension)}
	everything.Vector[0] = 1
	for group, wanted := range expected {
		publication, err := lifecycle.CapturePublication(ctx, p.ledger, corpus, []string{indexTarget})
		if err != nil {
			return err
		}
		read, err := bindGroup(group, p.at(), p.index.Schema(), publication,
			func(ctx context.Context, _ access.Snapshot) error { return ctx.Err() })
		if err != nil {
			return err
		}
		found, err := p.index.Retrieve(ctx, retrieval.Query[persistent.Intent]{
			Read: read, Intent: persistent.Intent{Embedding: everything},
			Options: retrieval.RetrieveOptions{TopK: p.entries},
		})
		if err != nil {
			return err
		}
		var got []string
		for _, d := range found.Documents() {
			place := d.SourceMapping.Fragments()[0].Location
			got = append(got, digest(place.Reference.Source, place.Reference.Revision,
				strconv.Itoa(place.Span.Start), d.Meta.Group, d.Content))
		}
		slices.Sort(got)
		slices.Sort(wanted)
		if !slices.Equal(got, wanted) {
			return errors.New("readers would get other paragraphs")
		}
	}
	return nil
}

// listOthers names earlier copies of this ledger. An entry unknown to it is an error.
func (p *pair) listOthers(input *lifecycle.Inventory, snapshot lifecycle.Snapshot, included map[string]bool) error {
	entries, err := os.ReadDir(p.indexRoot)
	if err != nil {
		return err
	}
	known := map[string]bool{}
	for _, manifest := range snapshot.Manifests {
		known[recordFolder(manifest.ID)] = true
	}
	for _, e := range entries {
		if e.Name() == "target.lock" || included[e.Name()] {
			continue
		}
		if !known[strings.TrimPrefix(e.Name(), stagePrefix)] {
			return fmt.Errorf("%w: a foreign entry", errIndex)
		}
		input.Unmanaged = append(input.Unmanaged, lifecycle.UnmanagedRecord{Target: indexTarget, Key: e.Name()})
	}
	return nil
}

func (p *pair) retrieve(
	ctx context.Context, read access.Binding, query dense.Embedding, limit int,
) (retrieval.ResultSet[groupMeta], error) {
	p.files.RLock()
	defer p.files.RUnlock()
	found, err := p.index.Retrieve(ctx, retrieval.Query[persistent.Intent]{
		Read: read, Intent: persistent.Intent{Embedding: query}, Options: retrieval.RetrieveOptions{TopK: limit},
	})
	if err != nil {
		return retrieval.NewResultSet[groupMeta](nil, nil), err
	}
	return found, nil
}

// capture pins the publications of a read that has already taken the position.
func (p *pair) capture(ctx context.Context, at int64) (access.Publication, error) {
	p.files.RLock()
	defer p.files.RUnlock()
	snapshot, err := p.ledger.Load(ctx, corpus)
	if err != nil {
		return access.Publication{}, err
	}
	if err = p.known(snapshot, at); err != nil {
		return access.Publication{}, err
	}
	return lifecycle.CapturePublication(ctx, p.ledger, corpus, []string{indexTarget})
}

func cloneRecords(records []record) ([]record, error) {
	out := slices.Clone(records)
	for i := range out {
		out[i].Value.Vector = slices.Clone(out[i].Value.Vector)
	}
	return out, nil
}

func samePayload(manifest lifecycle.Manifest, records []record) error {
	payload, err := payloadDigest(records)
	if err == nil && payload != manifest.Payload {
		err = ragy.ErrInvalidArgument
	}
	return err
}

func payloadDigest(records []record) (string, error) {
	encoded, err := json.Marshal(records)
	return digest(string(encoded)), err
}

// recordFolder is the name that dense/persistent gives to the copy of one operation. If
// the layout changes, the inventory verifier refuses the list instead of guessing.
func recordFolder(operationID string) string {
	sum := sha256.Sum256([]byte(operationID))
	return hex.EncodeToString(sum[:])
}
