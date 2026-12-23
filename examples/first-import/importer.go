//go:build darwin || linux

package firstimport

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/source"
)

// pipeline fingerprints everything that turns bytes into records.
const pipeline = "whole-text/v1"

// rightsPolicy returns the current rights of a document or an error when it may not be
// imported. It is asked before the source is read and again before publication.
type rightsPolicy func(ctx context.Context, key string) (documentAccess, error)

type importer struct {
	feed     feed
	rights   rightsPolicy
	storage  *storage
	executor *lifecycle.Executor[[]record]
	pipeline string
	pageSize int
}

func newImporter(from feed, rights rightsPolicy, storage *storage, pageSize int) (*importer, error) {
	if pageSize <= 0 || !savable(from.Name()) {
		return nil, ragy.ErrInvalidArgument
	}
	executor, err := lifecycle.NewExecutor(lifecycle.ExecutorConfig[[]record]{
		Now: time.Now, Store: storage.Ledger, ClonePayload: cloneRecords,
		Targets: []lifecycle.Registration[[]record]{{Name: indexTarget, Port: storage.Target}},
		ValidatePayload: func(manifest lifecycle.Manifest, records []record) error {
			payload, err := payloadDigest(records)
			if err != nil {
				return err
			}
			if payload != manifest.Payload {
				return ragy.ErrInvalidArgument
			}
			return nil
		},
	})
	if err != nil {
		return nil, err
	}
	return &importer{
		feed: from, rights: rights, storage: storage, executor: executor, pipeline: pipeline, pageSize: pageSize,
	}, nil
}

// Step works on one page. A returned page has entries that hold the cursor. An error
// means that the run stopped: repeat Step, after a restart if necessary.
func (im *importer) Step(ctx context.Context) (traversal, error) {
	state, err := im.storage.Progress.Load(ctx)
	if err != nil {
		return traversal{}, err
	}
	if len(state.Page) == 0 {
		if state, err = im.openPage(ctx, state); err != nil || state.Done {
			return state, err
		}
	}
	for i := range state.Page {
		if state.Page[i].resolved() {
			continue
		}
		if err = im.settle(ctx, &state, i); err != nil {
			return state, err
		}
	}
	if slices.ContainsFunc(state.Page, func(e entry) bool { return !e.resolved() }) {
		return state, nil
	}
	// The cursor and the closed page are one write.
	state.Cursor, state.Page = state.Page[len(state.Page)-1].Key, nil
	return state, im.storage.Progress.Save(ctx, state)
}

func (im *importer) openPage(ctx context.Context, state traversal) (traversal, error) {
	keys, err := im.list(ctx)
	if err != nil {
		return state, err
	}
	if state.Done || state.Pass == 0 {
		state = traversal{Pass: state.Pass + 1, Cursor: "", Done: false, Page: nil}
	}
	for _, key := range keys {
		if key > state.Cursor && len(state.Page) < im.pageSize {
			state.Page = append(state.Page, entry{Key: key, State: entryPending, Reason: "", Operation: nil})
		}
	}
	state.Done = len(state.Page) == 0
	return state, im.storage.Progress.Save(ctx, state)
}

func (im *importer) list(ctx context.Context) ([]string, error) {
	keys, err := im.feed.List(ctx)
	if err != nil {
		return nil, err
	}
	keys = slices.Clone(keys)
	slices.Sort(keys)
	if len(slices.Compact(slices.Clone(keys))) != len(keys) {
		return nil, fmt.Errorf("%w: repeated key", ragy.ErrInvalidArgument)
	}
	if slices.ContainsFunc(keys, func(key string) bool { return !savable(key) }) {
		return nil, fmt.Errorf("%w: key cannot be saved", ragy.ErrInvalidArgument)
	}
	return keys, nil
}

// settle ends with a saved entry, or with an error that stops the run.
func (im *importer) settle(ctx context.Context, state *traversal, index int) error {
	current := &state.Page[index]
	resolved, err := im.process(ctx, current, func() error { return im.storage.Progress.Save(ctx, *state) })
	if stopped := ctx.Err(); stopped != nil {
		return stopped
	}
	if stop, ok := errors.AsType[progressError](err); ok {
		return stop.error
	}
	current.State, current.Reason = resolved, ""
	if err != nil {
		current.State, current.Reason = entryHeld, reason(err)
	}
	return im.storage.Progress.Save(ctx, *state)
}

// progressError separates a failed state write from a problem of the document.
type progressError struct{ error }

func (im *importer) process(ctx context.Context, current *entry, save func() error) (entryState, error) {
	// The outcome of an earlier run comes first: a later refusal must not hide it.
	if err := im.reconcile(ctx, current.Key); err != nil {
		return entryHeld, err
	}
	rights, err := im.currentRights(ctx, current.Key)
	if err != nil {
		return entryHeld, err
	}
	if current.Operation != nil {
		usable, usableErr := im.usable(ctx, *current.Operation, rights)
		if usableErr != nil {
			return entryHeld, usableErr
		}
		if !usable {
			current.Operation = nil
		}
	}
	if current.Operation == nil {
		planned, planErr := im.admit(ctx, current.Key, rights)
		if planErr != nil || planned == nil {
			return entryReused, planErr
		}
		current.Operation = planned
		if err = save(); err != nil {
			return entryHeld, progressError{err}
		}
	}
	return entryDone, im.complete(ctx, *current.Operation)
}

// usable keeps the saved operation while its rights, transformation and place in the
// publication history are current.
func (im *importer) usable(ctx context.Context, op operation, rights documentAccess) (bool, error) {
	active, err := im.active(ctx, op.Original.Source)
	if err != nil {
		return false, err
	}
	return op.Rights == rights && op.Original.Transformation == im.pipeline &&
		(active.ID == op.Expected || active.ID == op.ID), nil
}

func (im *importer) currentRights(ctx context.Context, key string) (documentAccess, error) {
	rights, err := im.rights(ctx, key)
	if err != nil {
		return documentAccess{}, err
	}
	if !savable(rights.Organization) || !savable(rights.Group) {
		return documentAccess{}, fmt.Errorf("%w: rights", ragy.ErrInvalidArgument)
	}
	return rights, nil
}

// admit retains the original before it asks whether the work can be skipped. No
// operation without an error means that the skip is confirmed.
func (im *importer) admit(ctx context.Context, key string, rights documentAccess) (*operation, error) {
	data, err := im.feed.Read(ctx, key)
	if err != nil {
		return nil, err
	}
	op := operation{ID: "", Expected: "", Rights: rights, Original: source.Reference{
		Namespace: im.feed.Name(), Source: key, Revision: revisionOf(data), Transformation: im.pipeline,
		AccessFingerprint: rights.fingerprint(), Artifact: "document", Representation: "text",
	}}
	if _, err = buildRecords(op, data); err != nil {
		return nil, err
	}
	if err = im.storage.Originals.save(savedOriginal{Reference: op.Original, Access: rights}, data); err != nil {
		return nil, err
	}
	decision, err := im.decide(ctx, key, op.Original.Revision, rights)
	if err != nil {
		return nil, err
	}
	if decision.CanSkip() {
		return nil, nil //nolint:nilnil // no operation is the confirmed skip
	}
	op.Expected = decision.Publication
	op.ID = op.identity()
	return &op, nil
}

func (im *importer) decide(
	ctx context.Context, key, revision string, rights documentAccess,
) (lifecycle.ReuseDecision, error) {
	active, err := im.active(ctx, key)
	if err != nil {
		return lifecycle.ReuseDecision{}, err
	}
	// The copy adds its operation to the fingerprint. The whole value is compared, because
	// one pipeline name may start with another.
	transformation := im.pipeline
	if active.Identity.Transformation == copyTransformation(im.pipeline, active.ID) {
		transformation = active.Identity.Transformation
	}
	return im.executor.CheckReuse(ctx, lifecycle.Identity{
		Namespace: im.feed.Name(), Source: key, Revision: revision, Content: revision,
		Transformation: transformation, Access: rights.fingerprint(),
	}, []string{indexTarget})
}

// complete repeats the saved plan from the retained bytes and continues from the state
// that the ledger remembers.
func (im *importer) complete(ctx context.Context, op operation) error {
	// Both parts of the original must be there: a publication without it has no source.
	if _, err := im.storage.Originals.described(op.Original); err != nil {
		return err
	}
	data, err := im.storage.Originals.retained(op.Original)
	if err != nil {
		return err
	}
	records, err := buildRecords(op, data)
	if err != nil {
		return err
	}
	plan, err := op.manifest(records)
	if err != nil {
		return err
	}
	manifest, err := im.executor.Prepare(ctx, plan)
	if err != nil || !manifest.PublishedAt.IsZero() {
		return err
	}
	namespace := plan.Identity.Namespace
	if manifest.Targets[0].State != lifecycle.TargetReady {
		if _, err = im.executor.Stage(ctx, namespace, op.ID, indexTarget, records); err != nil {
			return err
		}
	}
	rights, err := im.currentRights(ctx, op.Original.Source)
	if err != nil {
		return err
	}
	if rights != op.Rights {
		return fmt.Errorf("%w: rights changed", lifecycle.ErrConflict)
	}
	_, err = im.executor.Publish(ctx, namespace, op.ID)
	return err
}

// reconcile asks the index about every operation that has lost its outcome.
func (im *importer) reconcile(ctx context.Context, key string) error {
	unknown, err := im.unknown(ctx, key)
	if err != nil {
		return err
	}
	for _, id := range unknown {
		if _, err = im.executor.Reconcile(ctx, im.feed.Name(), id, indexTarget); err != nil {
			return err
		}
	}
	return nil
}

// unknown names the operations of a document that may still be published although their
// outcome is not known. An operation that expects another publication can only conflict.
func (im *importer) unknown(ctx context.Context, key string) ([]string, error) {
	snapshot, err := im.storage.Ledger.Load(ctx, im.feed.Name())
	if err != nil {
		return nil, err
	}
	expected := published(snapshot, key).ID
	var out []string
	for _, manifest := range snapshot.Manifests {
		if manifest.Identity.Source == key && manifest.PublishedAt.IsZero() &&
			manifest.ExpectedPublication == expected &&
			slices.ContainsFunc(manifest.Targets, func(target lifecycle.Target) bool {
				return target.State == lifecycle.TargetUnknown
			}) {
			out = append(out, manifest.ID)
		}
	}
	return out, nil
}

// active returns the published manifest of a source, or a zero one.
func (im *importer) active(ctx context.Context, key string) (lifecycle.Manifest, error) {
	snapshot, err := im.storage.Ledger.Load(ctx, im.feed.Name())
	if err != nil {
		return lifecycle.Manifest{}, err
	}
	return published(snapshot, key), nil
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

// Exclude records the decision of the host to go on without a held document.
func (im *importer) Exclude(ctx context.Context, key string) error {
	state, err := im.storage.Progress.Load(ctx)
	if err != nil {
		return err
	}
	index := slices.IndexFunc(state.Page, func(e entry) bool { return e.Key == key })
	if index < 0 || state.Page[index].State != entryHeld {
		return errDecision
	}
	unknown, err := im.unknown(ctx, key)
	if err != nil {
		return err
	}
	if len(unknown) > 0 {
		return fmt.Errorf("%w: unknown outcome", errDecision)
	}
	if op := state.Page[index].Operation; op != nil {
		active, activeErr := im.active(ctx, key)
		if activeErr != nil {
			return activeErr
		}
		if active.ID == op.ID {
			return fmt.Errorf("%w: withdraw its publication first", errDecision)
		}
	}
	state.Page[index].State = entryExcluded
	return im.storage.Progress.Save(ctx, state)
}

// transformation names one built copy, so a rebuild never meets the old copy.
func (op operation) transformation() string {
	return copyTransformation(op.Original.Transformation, op.ID)
}

func copyTransformation(pipeline, operationID string) string { return pipeline + "+" + operationID }

func (op operation) manifest(records []record) (lifecycle.Manifest, error) {
	payload, err := payloadDigest(records)
	if err != nil {
		return lifecycle.Manifest{}, err
	}
	var artifacts []lifecycle.Artifact
	for _, r := range records {
		artifacts = append(artifacts, lifecycle.Artifact{
			Reference: r.Reference, Supports: []source.Reference{op.Original},
		})
	}
	return lifecycle.Manifest{
		ID: op.ID, Key: op.ID, Payload: payload, ExpectedPublication: op.Expected, State: lifecycle.Planned,
		Identity: lifecycle.Identity{
			Namespace: op.Original.Namespace, Source: op.Original.Source, Revision: op.Original.Revision,
			Content: op.Original.Revision, Transformation: op.transformation(), Access: op.Original.AccessFingerprint,
		},
		Targets: []lifecycle.Target{{
			Name: indexTarget, Required: true, State: lifecycle.TargetPending, Revision: "", Artifacts: artifacts,
		}},
	}, nil
}

func payloadDigest(records []record) (string, error) {
	encoded, err := json.Marshal(records)
	return revisionOf(encoded), err
}
