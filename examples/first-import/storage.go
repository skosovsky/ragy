//go:build darwin || linux

package firstimport

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/dense/persistent"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/lifecycle/filestore"
	"github.com/skosovsky/ragy/source"
)

const (
	indexTarget    = "dense"
	maxLedgerBytes = 8 << 20
	maxRecordBytes = 1 << 20
	// A record holds the text twice, and JSON may write one byte as six.
	maxDocumentBytes = maxRecordBytes / 16
	maxNameBytes     = 4 << 10
	maxIndexEntries  = 1000
	vectorDimensions = 2
)

type (
	record    = persistent.Record[documentAccess]
	stagePort = lifecycle.StagePort[[]record]
)

// storage keeps the four parts in separate directories of one root.
type storage struct {
	Originals *originalStore
	Progress  progressStore
	Ledger    lifecycle.Store
	Target    stagePort

	index     *persistent.Adapter[documentAccess]
	indexRoot string
	progress  *progressFile
}

func openStorage(root, namespace string) (*storage, error) {
	progress, err := openProgress(filepath.Join(root, "progress"), namespace)
	if err != nil {
		return nil, err
	}
	opened, err := openStores(root, namespace)
	if err != nil {
		return nil, errors.Join(err, progress.Close())
	}
	opened.Progress, opened.progress = progress, progress
	return opened, nil
}

func (s *storage) Close() error { return s.progress.Close() }

func openStores(root, namespace string) (*storage, error) {
	schema, err := documentSchema()
	if err != nil {
		return nil, err
	}
	originals, err := openOriginals(filepath.Join(root, "originals"), schema)
	if err != nil {
		return nil, err
	}
	ledger, err := filestore.New(filepath.Join(root, "ledger"), maxLedgerBytes)
	if err != nil {
		return nil, err
	}
	indexParent := filepath.Join(root, "index", digest(namespace))
	index, err := persistent.New(persistent.Config[documentAccess]{
		Root: indexParent, Namespace: namespace, Target: indexTarget, Store: ledger, Schema: schema,
		CloneMeta:       func(a documentAccess) (documentAccess, error) { return a, nil },
		Space:           indexSpace(),
		MaxCatalogBytes: maxRecordBytes, MaxPayloadBytes: maxRecordBytes,
		MaxRecords: maxIndexEntries, MaxScanRecords: maxIndexEntries,
	})
	if err != nil {
		return nil, err
	}
	folders, err := os.ReadDir(indexParent)
	if err != nil {
		return nil, err
	}
	if len(folders) != 1 {
		return nil, fmt.Errorf("%w: one index per source", ragy.ErrInvalidArgument)
	}
	return &storage{
		Originals: originals, Progress: nil, Ledger: ledger, Target: index,
		index: index, indexRoot: filepath.Join(indexParent, folders[0].Name()), progress: nil,
	}, nil
}

func documentSchema() (filter.Schema, error) {
	fields := filter.NewSchema()
	for _, name := range []string{"organization", "group"} {
		if _, err := fields.String(name); err != nil {
			return filter.Schema{}, err
		}
	}
	return fields.Build()
}

func indexSpace() dense.Space {
	return dense.Space{
		Metric: "normalized-dot", Model: "fixture", ModelRevision: "1", Configuration: "constant",
		VectorSpace: "dot", Dimension: vectorDimensions,
	}
}

// buildRecords makes one record of the whole text. A real host splits and embeds here.
// The vector is a constant, because this example is about recovery and not about search.
func buildRecords(op operation, data []byte) ([]record, error) {
	if len(data) == 0 || !utf8.Valid(data) {
		return nil, errUnreadable
	}
	names := len(op.Original.Namespace) + len(op.Original.Source) + len(op.Rights.Organization) + len(op.Rights.Group)
	if len(data) > maxDocumentBytes || names > maxNameBytes {
		return nil, fmt.Errorf("%w: index record", errLimit)
	}
	mapped, err := source.OriginalText(source.Locator{
		Reference: op.Original, Kind: source.TextLocation, Span: source.ByteSpan{Start: 0, End: len(data)},
	}, string(data))
	if err != nil {
		return nil, err
	}
	indexed := op.Original
	indexed.Transformation, indexed.Representation = op.transformation(), "dense-vector"
	return []record{{
		Reference: indexed, SourceMapping: mapped,
		Value: dense.Record[documentAccess]{
			ID: indexed.Artifact, Content: mapped.Text(), Meta: op.Rights, Space: indexSpace(), Vector: []float32{1, 0},
		},
	}}, nil
}

func cloneRecords(records []record) ([]record, error) {
	out := slices.Clone(records)
	for i := range out {
		out[i].Value.Vector = slices.Clone(out[i].Value.Vector)
	}
	return out, nil
}

// recordKey is the name that dense/persistent gives to the copy of one operation. If the
// layout changes, the inventory verifier refuses the list instead of guessing.
func recordKey(operationID string) string { return revisionOf([]byte(operationID)) }
