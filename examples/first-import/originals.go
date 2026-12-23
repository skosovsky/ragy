//go:build darwin || linux

package firstimport

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/source"
)

const originalsTarget = "originals"

// documentAccess is what the application knows about the rights to one document.
type documentAccess struct {
	Organization string `json:"organization"`
	Group        string `json:"group"`
}

func (a documentAccess) fingerprint() string { return digest(a.Organization, a.Group) }

type savedOriginal struct {
	Reference source.Reference `json:"reference"`
	Access    documentAccess   `json:"access"`
}

// originalStore retains the exact bytes of every admitted revision with its rights.
type originalStore struct {
	directory string
	schema    filter.Schema
	onLoad    func(source.Reference)
}

func openOriginals(directory string, schema filter.Schema) (*originalStore, error) {
	if err := os.MkdirAll(directory, privateFolder); err != nil {
		return nil, err
	}
	return &originalStore{directory: directory, schema: schema, onLoad: nil}, nil
}

// save writes the description last, so a described original always has its bytes.
func (o *originalStore) save(original savedOriginal, data []byte) error {
	described, err := json.Marshal(original)
	if err != nil {
		return err
	}
	name, err := originalName(original.Reference)
	if err != nil {
		return err
	}
	if err = writeFile(o.directory, name+".data", data); err != nil {
		return err
	}
	return writeFile(o.directory, name+".json", described)
}

func originalName(ref source.Reference) (string, error) {
	encoded, err := json.Marshal(ref)
	return revisionOf(encoded), err
}

// retained serves the importer itself, which has checked the rights by its own policy.
func (o *originalStore) retained(ref source.Reference) ([]byte, error) {
	name, err := originalName(ref)
	if err != nil {
		return nil, err
	}
	data, err := os.ReadFile(filepath.Join(o.directory, name+".data"))
	if err != nil {
		return nil, err
	}
	if revisionOf(data) != ref.Revision {
		return nil, ragy.ErrProtocol
	}
	return data, nil
}

// read serves a reader: rights and the exact revision are checked before the bytes load.
func (o *originalStore) read(ctx context.Context, read access.Binding, ref source.Reference) ([]byte, error) {
	reader, err := source.NewReader(source.ReadConfig[documentAccess, []byte]{
		Target: originalsTarget, Schema: o.schema, Catalog: o, Loader: o,
		Attributes: func(a documentAccess) (filter.RawAttributes, error) {
			return filter.RawAttributes{"organization": a.Organization, "group": a.Group}, nil
		},
		ValidatePayload: func(ref source.Reference, data []byte) error {
			if revisionOf(data) != ref.Revision {
				return ragy.ErrProtocol
			}
			return nil
		},
		ClonePayload: func(data []byte) ([]byte, error) { return bytes.Clone(data), nil },
	})
	if err != nil {
		return nil, err
	}
	found, err := reader.Lookup(ctx, source.LookupRequest{
		Read: read, References: []source.Reference{ref}, Filters: filter.Condition{},
	})
	if err != nil {
		return nil, err
	}
	return found[0].Payload, nil
}

// described returns the saved description of exactly this reference.
func (o *originalStore) described(ref source.Reference) (savedOriginal, error) {
	name, err := originalName(ref)
	if err != nil {
		return savedOriginal{}, err
	}
	data, err := os.ReadFile(filepath.Join(o.directory, name+".json"))
	if err != nil {
		return savedOriginal{}, err
	}
	var saved savedOriginal
	if err = json.Unmarshal(data, &saved); err != nil {
		return savedOriginal{}, err
	}
	// The reference is the exact key, and its fingerprint covers the readable rights.
	if saved.Reference != ref || saved.Access.fingerprint() != ref.AccessFingerprint {
		return savedOriginal{}, ragy.ErrProtocol
	}
	return saved, nil
}

func (o *originalStore) Describe(
	ctx context.Context,
	request source.LookupRequest,
) ([]source.Descriptor[documentAccess], error) {
	var out []source.Descriptor[documentAccess]
	for _, ref := range request.References {
		saved, err := o.described(ref)
		if errors.Is(err, fs.ErrNotExist) {
			continue
		}
		if err != nil {
			return nil, err
		}
		out = append(out, source.Descriptor[documentAccess](saved))
	}
	return out, ctx.Err()
}

func (o *originalStore) Load(
	ctx context.Context,
	request source.LookupRequest,
) ([]source.Materialized[[]byte], error) {
	var out []source.Materialized[[]byte]
	for _, ref := range request.References {
		if o.onLoad != nil {
			o.onLoad(ref)
		}
		data, err := o.retained(ref)
		if err != nil {
			return nil, err
		}
		out = append(out, source.Materialized[[]byte]{Reference: ref, Payload: data})
	}
	return out, ctx.Err()
}
