//go:build darwin || linux

package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	originalsName = "originals"
	readLife      = time.Minute
	resultLimit   = 10
	// Ten of the longest texts fit even when JSON writes every sign in six.
	messageRunes = resultLimit*6*maxText + 1000
)

// bind gives one group the present publications. The position is taken with them, and
// authority decides at every later check whether this position may still be read.
func (p *pair) bind(
	ctx context.Context, group string, authority func(context.Context, int) error,
) (access.Binding, int, error) {
	none := access.Binding{}
	p.files.RLock()
	at := p.position
	indexed, err := lifecycle.CapturePublication(ctx, p.ledger, corpus, []string{indexTarget})
	p.files.RUnlock()
	if err != nil {
		return none, 0, err
	}
	targets := indexed.Targets()
	for _, target := range slices.Clone(targets) {
		target.Target, target.Transformation = originalsName, textVersion
		targets = append(targets, target)
	}
	publication, err := access.PinPublication(indexed.Reference(), targets)
	if err != nil {
		return none, 0, err
	}
	schema := p.index.Schema()
	field, err := schema.StringField("group")
	if err != nil {
		return none, 0, err
	}
	builder, err := filter.NewBuilder(schema)
	if err != nil {
		return none, 0, err
	}
	mandatory, err := filter.Eq(builder, field, group).Build()
	if err != nil {
		return none, 0, err
	}
	now := time.Now()
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity: "group/" + group, PolicyEpoch: int64(at) + 1, IssuedAt: now, ExpiresAt: now.Add(readLife),
		},
		Schema: schema, Mandatory: mandatory, Publication: publication, Now: time.Now,
		Authority: access.AuthorityFunc(func(ctx context.Context, _ access.Snapshot) error {
			return errors.Join(authority(ctx, at), ctx.Err())
		}),
	})
	return read, at, err
}

// reading keeps one pair to its end. A switch meanwhile does not move it.
type reading struct {
	host  *host
	pair  *pair
	group string
	read  access.Binding
}

// open takes the active pair once.
func (h *host) open(ctx context.Context, group string) (*reading, error) {
	return h.openOn(ctx, h.selected(), group)
}

func (h *host) openOn(ctx context.Context, p *pair, group string) (*reading, error) {
	// A later removal or a lost right ends the read, and an unapplied one does not start it.
	allowed := func(_ context.Context, at int) error {
		if h.restricted.Load() > int64(at) {
			return errBehind
		}
		return nil
	}
	read, at, err := p.bind(ctx, group, allowed)
	if err != nil {
		return nil, err
	}
	if err = allowed(ctx, at); err != nil {
		return nil, err
	}
	return &reading{host: h, pair: p, group: group, read: read}, nil
}

// ask encodes the question with the encoder of the same pair.
func (r *reading) ask(ctx context.Context, text string) (retrieval.ResultSet[meta], error) {
	none := retrieval.NewResultSet[meta](nil, nil)
	if prepared(text) {
		return none, errPrepared
	}
	if err := r.read.Check(ctx); err != nil {
		return none, err
	}
	vectors, err := r.pair.encoder.encode(ctx, embedding.Query, []string{text})
	if err != nil {
		return none, err
	}
	return r.pair.nearest(ctx, r.read, vectors[0], resultLimit)
}

// question names the document that must come first, its title and a verbatim quote.
// Hidden names a document that must not be found at all. Key may be empty then.
type question struct{ Text, Group, Key, Title, Quote, Hidden string }

// answer is what a pair gave. Two pairs can be compared by it.
type answer struct{ Question, Key, Title, Group, Quote string }

// known catches a misspelled key, which would hide nothing.
func (h *host) known(key string) bool {
	return slices.ContainsFunc(h.present(), func(d document) bool { return d.Key == key })
}

// check asks one pair every question. The first difference is an error.
func (h *host) check(ctx context.Context, p *pair, control []question) ([]answer, error) {
	out := make([]answer, 0, len(control))
	for _, q := range control {
		if q.Key == "" && q.Hidden == "" || q.Hidden != "" && !h.known(q.Hidden) {
			return nil, ragy.ErrInvalidArgument
		}
		r, err := h.openOn(ctx, p, q.Group)
		if err != nil {
			return nil, err
		}
		found, err := r.ask(ctx, q.Text)
		if err != nil {
			return nil, err
		}
		got, err := r.answer(ctx, q, found)
		if err != nil {
			return nil, fmt.Errorf("%s, %q: %w", p.name, q.Text, err)
		}
		out = append(out, got)
	}
	return out, nil
}

func (r *reading) answer(ctx context.Context, q question, found retrieval.ResultSet[meta]) (answer, error) {
	for _, d := range found.Documents() {
		if d.Meta.Group != q.Group || keyOf(d) == q.Hidden {
			return answer{}, errAnswer
		}
	}
	if q.Key == "" {
		return answer{Question: q.Text, Group: q.Group}, nil
	}
	if found.Len() == 0 {
		return answer{}, errAnswer
	}
	first := found.Documents()[0]
	location := first.SourceMapping.Fragments()[0].Location
	if keyOf(first) != q.Key || first.Meta.Title != q.Title || q.Quote == "" {
		return answer{}, errAnswer
	}
	report, err := r.message(ctx, found, map[string][]retrieval.DeliveryPart{q.Key: {{
		OriginalIndex: 0, Span: source.ByteSpan{Start: 0, End: len(first.Content)}, Location: location,
	}}})
	if err != nil {
		return answer{}, err
	}
	quote, ok := quoteIn(report.Delivered, q.Key, q.Quote)
	if !ok || report.Groups[q.Key].State != retrieval.DeliveryConfirmed {
		return answer{}, errAnswer
	}
	if err = r.verify(ctx, report.Delivered, quote); err != nil {
		return answer{}, err
	}
	return answer{
		Question: q.Text,
		Key:      keyOf(first),
		Title:    first.Meta.Title,
		Group:    first.Meta.Group,
		Quote:    q.Quote,
	}, nil
}

// keyOf names the source document. The index gives its own ID to a result.
func keyOf(d retrieval.Document[meta]) string {
	return d.SourceMapping.Fragments()[0].Location.Reference.Source
}

// quoteIn looks only at the delivered parts of one document.
func quoteIn(delivered retrieval.DeliveredText, key, text string) (documents.Quote, bool) {
	for _, e := range delivered.Elements {
		parts := e.Mapping.Fragments()
		if len(parts) == 0 || parts[0].Location.Reference.Source != key {
			continue
		}
		if start := strings.Index(delivered.Text[e.Span.Start:e.Span.End], text); start >= 0 {
			return documents.Quote{
				Fragment: e.SnippetIndex, Span: source.ByteSpan{Start: start, End: start + len(text)}, Text: text,
			}, true
		}
	}
	return documents.Quote{}, false
}

type message struct {
	Render string   `json:"render"`
	Data   []string `json:"untrusted_data"`
}

// message builds the final request and confirms the required part in its exact bytes.
func (r *reading) message(
	ctx context.Context, found retrieval.ResultSet[meta], required map[string][]retrieval.DeliveryPart,
) (retrieval.DeliveryReport[string], error) {
	return retrieval.CheckDelivery(ctx, r.read, found, retrieval.DeliveryOptions[string, meta]{
		Required: required,
		Render: retrieval.ArtifactRenderOptions[meta]{
			Resource:  retrieval.RuneResource(messageRunes),
			CloneMeta: func(m meta) (meta, error) { return m, nil },
			DedupKey:  func(d retrieval.Document[meta]) string { return d.ID },
		},
		Serialize: func(ctx context.Context, render string, parts []string) (string, error) {
			body, err := json.Marshal(message{Render: render, Data: parts})
			if err != nil {
				return "", err
			}
			return string(body), ctx.Err()
		},
		Decode: decodeMessage,
	})
}

func decodeMessage(ctx context.Context, body string) (retrieval.DeliveryProjection, error) {
	var decoded message
	if json.Unmarshal([]byte(body), &decoded) != nil {
		return retrieval.DeliveryProjection{}, ragy.ErrProtocol
	}
	out := retrieval.DeliveryProjection{RenderID: decoded.Render}
	var text strings.Builder
	for i, part := range decoded.Data {
		start := text.Len()
		text.WriteString(part)
		out.Elements = append(out.Elements, retrieval.DeliveryElement{
			SnippetIndex: i, Span: source.ByteSpan{Start: start, End: text.Len()},
		})
		text.WriteByte('\n')
	}
	out.Text = text.String()
	return out, ctx.Err()
}

// verify compares a quote with the message and with the original of the source. It fails unless
// both have the exact text.
func (r *reading) verify(
	ctx context.Context, delivered retrieval.DeliveredText, quote documents.Quote,
) error {
	kept := originals{r.host, r.group}
	hydrator, err := documents.NewHydrator(documents.HydrationConfig[string, meta]{
		Target:     originalsName,
		Schema:     r.pair.index.Schema(),
		Catalog:    kept,
		Loader:     kept,
		Attributes: func(group string) (filter.RawAttributes, error) { return filter.RawAttributes{"group": group}, nil },
		CloneMeta:  func(m meta) (meta, error) { return m, nil },
	})
	if err != nil {
		return err
	}
	checked, err := hydrator.VerifyQuotes(ctx, documents.QuoteRequest{
		Read: r.read, Delivered: delivered, Quotes: []documents.Quote{quote},
	})
	if err != nil {
		return err
	}
	if !checked.Results[0].Verified {
		return errAnswer
	}
	return nil
}

// originals serves the exact revisions of one group from the source.
type originals struct {
	host  *host
	group string
}

func (o originals) find(ref source.Reference) (document, bool) {
	for _, d := range o.host.present() {
		if !d.Deleted && d.Group == o.group && original(d) == ref {
			return d, true
		}
	}
	return document{}, false
}

func (o originals) Describe(ctx context.Context, request source.LookupRequest) ([]source.Descriptor[string], error) {
	var out []source.Descriptor[string]
	for _, ref := range request.References {
		if _, found := o.find(ref); found {
			out = append(out, source.Descriptor[string]{Reference: ref, Access: o.group})
		}
	}
	return out, ctx.Err()
}

func (o originals) Load(
	ctx context.Context, request source.LookupRequest,
) ([]source.Materialized[retrieval.Document[meta]], error) {
	var out []source.Materialized[retrieval.Document[meta]]
	for _, ref := range request.References {
		if d, found := o.find(ref); found {
			out = append(out, source.Materialized[retrieval.Document[meta]]{
				Reference: ref,
				Payload: retrieval.Document[meta]{
					ID: ref.Artifact, Content: d.Text, Meta: meta{Title: d.Title, Group: d.Group},
				},
			})
		}
	}
	return out, ctx.Err()
}
