//go:build darwin || linux

package firstimport

import (
	"context"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/lifecycle"
)

// inventoryReport is a diagnosis. Neither Missing nor Foreign permits a deletion.
type inventoryReport struct {
	Receipt lifecycle.InventoryReceipt
	// Foreign names index entries that belong to no operation of the ledger.
	Foreign []string
}

// Inventory compares a fresh list of the source with the ledger and the real index. It is
// complete only after a finished pass with every listed document published.
func (im *importer) Inventory(ctx context.Context) (inventoryReport, error) {
	state, err := im.storage.Progress.Load(ctx)
	if err != nil {
		return inventoryReport{}, err
	}
	keys, err := im.list(ctx)
	if err != nil {
		return inventoryReport{}, err
	}
	snapshot, err := im.storage.Ledger.Load(ctx, im.feed.Name())
	if err != nil {
		return inventoryReport{}, err
	}
	input := lifecycle.Inventory{
		Namespace: im.feed.Name(), Kind: lifecycle.CompleteInventory, Coverage: lifecycle.FullInventory,
		Watermark: "", Targets: []string{indexTarget}, Manifests: nil, Unmanaged: nil,
	}
	complete := state.Done
	included := map[string]bool{}
	for _, key := range keys {
		manifest := published(snapshot, key)
		if manifest.ID == "" || manifest.Tombstone {
			complete = false
			continue
		}
		// Cleanup of old copies moves an active manifest to later states. An inventory
		// names the publication itself.
		manifest.State, manifest.Checkpoint = lifecycle.Published, ""
		input.Manifests = append(input.Manifests, manifest)
		included[recordKey(manifest.ID)] = true
	}
	if !complete {
		input.Kind, input.Coverage = lifecycle.DeltaInventory, lifecycle.PartialInventory
	}
	foreign, err := im.unmanaged(&input, snapshot, included)
	if err != nil {
		return inventoryReport{}, err
	}
	input.Watermark = watermark(state.Pass, input, snapshot)
	verifier, err := lifecycle.NewFencedInventoryVerifier(
		map[string]lifecycle.InventoryObserver{indexTarget: im.storage.index})
	if err != nil {
		return inventoryReport{}, err
	}
	bootstrap, err := lifecycle.NewBootstrapper(im.storage.Ledger, verifier)
	if err != nil {
		return inventoryReport{}, err
	}
	// Import answers a repeated snapshot with the old receipt, so the index is checked first.
	if _, err = verifier.VerifyInventory(ctx, input); err != nil {
		return inventoryReport{}, err
	}
	receipt, err := bootstrap.Import(ctx, input)
	return inventoryReport{Receipt: receipt, Foreign: foreign}, err
}

// unmanaged names every index entry outside this inventory. Copies of known operations
// are earlier revisions or missing documents, the rest is foreign.
func (im *importer) unmanaged(
	input *lifecycle.Inventory, snapshot lifecycle.Snapshot, included map[string]bool,
) ([]string, error) {
	entries, err := os.ReadDir(im.storage.indexRoot)
	if err != nil {
		return nil, err
	}
	known := map[string]bool{}
	for _, manifest := range snapshot.Manifests {
		known[recordKey(manifest.ID)] = true
	}
	var foreign []string
	for _, e := range entries {
		if e.Name() == "target.lock" || included[e.Name()] {
			continue
		}
		input.Unmanaged = append(input.Unmanaged, lifecycle.UnmanagedRecord{Target: indexTarget, Key: e.Name()})
		// A crash may leave an unfinished or a half removed copy of a known operation.
		key := strings.TrimPrefix(strings.TrimPrefix(e.Name(), ".stage-"), ".retired-")
		if !known[key] {
			foreign = append(foreign, e.Name())
		}
	}
	return foreign, nil
}

// watermark repeats for the same observation and changes with any part of it, so an old
// receipt never answers for a new state.
func watermark(pass int, input lifecycle.Inventory, snapshot lifecycle.Snapshot) string {
	parts := []string{strconv.Itoa(pass), string(input.Kind)}
	for _, manifest := range input.Manifests {
		parts = append(parts, manifest.ID)
	}
	parts = append(parts, "unmanaged")
	for _, r := range input.Unmanaged {
		parts = append(parts, r.Key)
	}
	parts = append(parts, "published")
	var active []string
	for _, publication := range snapshot.Publications {
		active = append(active, publication.Manifest)
	}
	slices.Sort(active)
	return digest(append(parts, active...)...)
}

// Withdraw is the separate decision after a missing document was confirmed. It removes
// this exact publication from reads. The copy and the original stay for their own policy.
func (im *importer) Withdraw(ctx context.Context, publication lifecycle.Publication) error {
	snapshot, err := im.storage.Ledger.Load(ctx, im.feed.Name())
	if err != nil {
		return err
	}
	index := slices.IndexFunc(snapshot.Manifests, func(m lifecycle.Manifest) bool {
		return m.ID == publication.Manifest && m.Identity.Source == publication.Source && !m.Tombstone
	})
	if index < 0 {
		return ragy.ErrInvalidArgument
	}
	id := digest("withdraw", im.feed.Name(), publication.Source, publication.Manifest)
	// A repeat succeeds only while the withdrawal itself is active.
	if active := published(snapshot, publication.Source).ID; active != publication.Manifest && active != id {
		return lifecycle.ErrConflict
	}
	if _, err = im.executor.Prepare(ctx, lifecycle.Manifest{
		ID: id, Key: id, Payload: id, Identity: snapshot.Manifests[index].Identity,
		ExpectedPublication: publication.Manifest, Tombstone: true, State: lifecycle.Planned, PublishedAt: time.Time{},
	}); err != nil {
		return err
	}
	_, err = im.executor.Publish(ctx, im.feed.Name(), id)
	return err
}
