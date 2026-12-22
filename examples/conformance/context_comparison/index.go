package main

import (
	"context"
	"fmt"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/chunking"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lexical"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	sourceTarget  = "rental-text"
	indexField    = "index_text"
	scopeField    = "scope"
	chunkRunes    = 240
	searchTopK    = 3
	bindingExpiry = 2 * time.Minute
)

// chunkMeta keeps the derived index text apart from the quoted Content.
type chunkMeta struct {
	Scope     string `json:"scope"`
	Document  string `json:"document"`
	Chunk     int    `json:"chunk"`
	IndexText string `json:"index_text"`
}

func cloneMeta(m chunkMeta) (chunkMeta, error) { return m, nil }

// host owns the stored revisions, their outlines and the chunk ranges.
type host struct {
	order  []string
	store  map[string]retained
	chunks map[string][]chunking.Chunk[struct{}]
	schema filter.Schema
	reader *documents.Hydrator[string, chunkMeta]
}

func newHost(ctx context.Context, docs []rentalDocument) (*host, error) {
	h := &host{store: map[string]retained{}, chunks: map[string][]chunking.Chunk[struct{}]{}}
	for _, d := range docs {
		stored, err := retain(ctx, d)
		if err != nil {
			return nil, fmt.Errorf("document %s: %w", d.ID, err)
		}
		if _, duplicate := h.store[d.ID]; duplicate {
			return nil, fmt.Errorf("duplicate document %s", d.ID)
		}
		if h.chunks[d.ID], err = split(ctx, stored, d.Format); err != nil {
			return nil, fmt.Errorf("document %s: %w", d.ID, err)
		}
		h.store[d.ID] = stored
		h.order = append(h.order, d.ID)
	}
	fields := filter.NewSchema()
	for _, name := range []string{scopeField, "document", indexField} {
		if _, err := fields.String(name); err != nil {
			return nil, err
		}
	}
	if _, err := fields.Int("chunk"); err != nil {
		return nil, err
	}
	var err error
	if h.schema, err = fields.Build(); err != nil {
		return nil, err
	}
	h.reader, err = newReader(h.schema, memoryStore(h.store))
	return h, err
}

func retain(ctx context.Context, d rentalDocument) (retained, error) {
	out := retained{scope: d.Scope, text: d.Text, reference: source.Reference{
		Namespace: "rental", Source: d.ID, Revision: d.Revision, Transformation: transformation,
		AccessFingerprint: d.Scope, Artifact: d.ID, Representation: "utf8-text",
	}}
	var err error
	switch d.Format {
	case formatMarkdown:
		out.outline, err = markdownOutline(ctx, d.Text)
	case formatHTML:
		out.text, out.outline, err = htmlText(d.Text)
	default:
		err = ragy.ErrUnsupported
	}
	return out, err
}

// split returns the same original chunks for every profile. Context carries the
// heading path, Content stays an exact slice of the retained text.
func split(ctx context.Context, d retained, format string) ([]chunking.Chunk[struct{}], error) {
	mapping, err := source.OriginalText(d.location(source.ByteSpan{Start: 0, End: len(d.text)}), d.text)
	if err != nil {
		return nil, err
	}
	recursive, err := chunking.NewRecursive[struct{}](chunkRunes, 0, []string{"\n\n", "\n", " "})
	if err != nil {
		return nil, err
	}
	doc := retrieval.Document[struct{}]{ID: d.reference.Artifact, Content: d.text, SourceMapping: mapping}
	var chunks []chunking.Chunk[struct{}]
	if format == formatMarkdown {
		splitter, splitErr := chunking.NewMarkdown(recursive)
		if splitErr != nil {
			return nil, splitErr
		}
		chunks, err = splitter.Split(ctx, doc)
	} else {
		chunks, err = recursive.Split(ctx, doc)
	}
	for i := range chunks {
		chunks[i].Context = headingPath(d.outline, chunks[i].InputSpan.Start)
	}
	return chunks, err
}

// withHeadingPath is the index policy under test.
func withHeadingPath(c chunking.Chunk[struct{}]) (string, error) {
	if c.Context == "" {
		return c.Content, nil
	}
	return c.Context + "\n" + c.Content, nil
}

type indexPolicy func(chunking.Chunk[struct{}]) (string, error)

// index passes every chunk to the snapshot. The snapshot keeps only those that
// the binding admits, so hidden texts do not affect term statistics.
func (h *host) index(
	ctx context.Context,
	read access.Binding,
	policy indexPolicy,
) (*lexical.BM25Snapshot[chunkMeta], error) {
	var docs []retrieval.Document[chunkMeta]
	for _, id := range h.order {
		projected, err := h.project(id, policy)
		if err != nil {
			return nil, err
		}
		docs = append(docs, projected...)
	}
	config := lexical.Config[chunkMeta]{SearchFields: []string{indexField}}
	return lexical.NewBM25Snapshot(ctx, h.schema, config, read, docs, cloneMeta)
}

func (h *host) project(id string, policy indexPolicy) ([]retrieval.Document[chunkMeta], error) {
	type config = chunking.ProjectionConfig[struct{}, struct{}, chunkMeta]
	projected, err := chunking.ProjectDocuments(h.chunks[id], config{
		Source:    chunking.SourceDescriptor[struct{}]{ID: id},
		IndexText: policy,
		MetadataProjector: chunking.MetadataProjectorFunc[struct{}, struct{}, chunkMeta](func(
			_ chunking.SourceDescriptor[struct{}], c chunking.Chunk[struct{}], _ chunking.ChunkIdentity,
		) (chunkMeta, error) {
			return chunkMeta{Scope: h.store[id].scope, Document: id, Chunk: c.Index}, nil
		}),
	})
	if err != nil {
		return nil, err
	}
	docs := make([]retrieval.Document[chunkMeta], len(projected))
	for i, p := range projected {
		docs[i] = p.Document
		docs[i].Meta.IndexText = p.IndexText
	}
	return docs, nil
}

// bind pins every stored revision.
func (h *host) bind(scope string, authority access.AuthorityFunc) (access.Binding, error) {
	targets := make([]access.TargetRevision, 0, len(h.order))
	for _, id := range h.order {
		ref := h.store[id].reference
		targets = append(targets, access.TargetRevision{
			Target: sourceTarget, Namespace: ref.Namespace, Source: ref.Source, Revision: ref.Revision,
			Transformation: ref.Transformation, AccessFingerprint: ref.AccessFingerprint,
		})
	}
	publication, err := access.PinPublication("rental-r1", targets)
	if err != nil {
		return access.Binding{}, err
	}
	return h.bindTo(publication, scope, authority)
}

// bindTo limits the reader to public documents and its own scope.
func (h *host) bindTo(
	publication access.Publication,
	scope string,
	authority access.AuthorityFunc,
) (access.Binding, error) {
	fields := filter.NewSchema()
	field, err := fields.String(scopeField)
	if err != nil {
		return access.Binding{}, err
	}
	builder, err := filter.NewBuilder(h.schema)
	if err != nil {
		return access.Binding{}, err
	}
	mandatory, err := filter.In(builder, field, publicScope, scope).Build()
	if err != nil {
		return access.Binding{}, err
	}
	now := time.Now()
	return access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity: "reader/" + scope, PolicyEpoch: 1, IssuedAt: now, ExpiresAt: now.Add(bindingExpiry),
		},
		Mandatory: mandatory, Schema: h.schema, Publication: publication, Now: time.Now, Authority: authority,
	})
}

// memoryStore stands in for the host storage of retained revisions.
type memoryStore map[string]retained

func (m memoryStore) Describe(ctx context.Context, r source.LookupRequest) ([]source.Descriptor[string], error) {
	var out []source.Descriptor[string]
	for _, ref := range r.References {
		if d, exists := m[ref.Artifact]; exists && d.reference == ref {
			out = append(out, source.Descriptor[string]{Reference: ref, Access: d.scope})
		}
	}
	return out, ctx.Err()
}

func (m memoryStore) Load(
	ctx context.Context,
	r source.LookupRequest,
) ([]source.Materialized[retrieval.Document[chunkMeta]], error) {
	var out []source.Materialized[retrieval.Document[chunkMeta]]
	for _, ref := range r.References {
		if d, exists := m[ref.Artifact]; exists && d.reference == ref {
			out = append(out, source.Materialized[retrieval.Document[chunkMeta]]{
				Reference: ref, Payload: retrieval.Document[chunkMeta]{ID: ref.Artifact, Content: d.text},
			})
		}
	}
	return out, ctx.Err()
}

type sourceStore interface {
	source.Catalog[string]
	source.Loader[retrieval.Document[chunkMeta]]
}

func newReader(schema filter.Schema, store sourceStore) (*documents.Hydrator[string, chunkMeta], error) {
	return documents.NewHydrator(documents.HydrationConfig[string, chunkMeta]{
		Target: sourceTarget, Schema: schema, Catalog: store, Loader: store, CloneMeta: cloneMeta,
		Attributes: func(scope string) (filter.RawAttributes, error) {
			return filter.RawAttributes{scopeField: scope}, nil
		},
	})
}
