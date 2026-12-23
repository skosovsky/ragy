//go:build darwin || linux

package spaceswitch

import (
	"context"
	"encoding/json"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	readLife     = time.Minute
	messageRunes = 4000
)

// session is one read. It keeps the pair, its position and its publication to the end.
type session struct {
	host  *host
	name  string
	pair  *pair
	group string
	read  access.Binding
	once  sync.Once
}

// Open takes the active pair once. A read never moves to another pair.
func (h *host) Open(ctx context.Context, group string) (*session, error) {
	return h.openOn(ctx, "", group)
}

// openOn reads one named pair, which only the measurement before a switch needs.
func (h *host) openOn(ctx context.Context, name, group string) (*session, error) {
	if strings.TrimSpace(group) == "" || !utf8.ValidString(group) {
		return nil, ragy.ErrInvalidArgument
	}
	h.mu.Lock()
	if name == "" {
		name = h.selected.Active
	}
	p, err := h.lookup(name)
	if err != nil {
		h.mu.Unlock()
		return nil, err
	}
	p.readers++
	h.mu.Unlock()
	s := &session{host: h, name: name, pair: p, group: group}
	if err = s.bind(ctx); err != nil {
		s.Close()
		return nil, err
	}
	return s, nil
}

// bind takes the position before the publication: a later removal then stops this read.
func (s *session) bind(ctx context.Context) error {
	at := s.pair.at()
	if s.host.journal.restriction() > at {
		return errBehind
	}
	indexed, err := s.pair.capture(ctx, at)
	if err != nil {
		return err
	}
	targets := indexed.Targets()
	for _, target := range slices.Clone(targets) {
		target.Target, target.Transformation = originalsName, textVersion
		targets = append(targets, target)
	}
	publication, err := access.PinPublication(indexed.Reference(), targets)
	if err != nil {
		return err
	}
	s.read, err = bindGroup(s.group, at, s.pair.index.Schema(), publication,
		func(ctx context.Context, _ access.Snapshot) error {
			if s.host.journal.restriction() > at {
				return errBehind
			}
			return ctx.Err()
		})
	return err
}

// bindGroup makes the group of the reader a mandatory condition of every read.
func bindGroup(
	group string, at int64, schema filter.Schema, publication access.Publication, authority access.AuthorityFunc,
) (access.Binding, error) {
	field, err := schema.StringField("group")
	if err != nil {
		return access.Binding{}, err
	}
	builder, err := filter.NewBuilder(schema)
	if err != nil {
		return access.Binding{}, err
	}
	mandatory, err := filter.Eq(builder, field, group).Build()
	if err != nil {
		return access.Binding{}, err
	}
	now := time.Now()
	return access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity: "group/" + group, PolicyEpoch: at + 1, IssuedAt: now, ExpiresAt: now.Add(readLife),
		},
		Schema: schema, Mandatory: mandatory, Publication: publication, Now: time.Now, Authority: authority,
	})
}

func (s *session) Pair() string { return s.name }

func (s *session) Close() {
	s.once.Do(func() {
		s.host.mu.Lock()
		defer s.host.mu.Unlock()
		s.pair.readers--
	})
}

// Search encodes the question with the encoder of the same pair.
func (s *session) Search(ctx context.Context, text string, limit int) (retrieval.ResultSet[groupMeta], error) {
	none := retrieval.NewResultSet[groupMeta](nil, nil)
	if err := s.read.Check(ctx); err != nil {
		return none, err
	}
	vectors, _, err := encodeTexts(ctx, s.pair.encoder, embedding.Query, []string{text})
	if err != nil {
		return none, err
	}
	return s.pair.retrieve(ctx, s.read, vectors[0], limit)
}

type message struct {
	Render string   `json:"render"`
	Data   []string `json:"untrusted_data"`
}

// Message builds the final request and confirms the required parts in its exact bytes.
func (s *session) Message(
	ctx context.Context, found retrieval.ResultSet[groupMeta], required map[string][]retrieval.DeliveryPart,
) (retrieval.DeliveryReport[string], error) {
	return retrieval.CheckDelivery(ctx, s.read, found, retrieval.DeliveryOptions[string, groupMeta]{
		Required: required,
		Render: retrieval.ArtifactRenderOptions[groupMeta]{
			Resource:  retrieval.RuneResource(messageRunes),
			CloneMeta: func(m groupMeta) (groupMeta, error) { return m, nil },
			DedupKey:  func(d retrieval.Document[groupMeta]) string { return d.ID },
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
	canonical, err := json.Marshal(decoded)
	if err != nil || string(canonical) != body {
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

// Quotes compares quotes with the delivered request and with the retained original.
func (s *session) Quotes(
	ctx context.Context, delivered retrieval.DeliveredText, quotes []documents.Quote,
) (documents.QuoteReport, error) {
	hydrator, err := documents.NewHydrator(documents.HydrationConfig[string, groupMeta]{
		Target:     originalsName,
		Schema:     s.pair.index.Schema(),
		Catalog:    originals{s.host.journal, s.group},
		Loader:     originals{s.host.journal, s.group},
		Attributes: func(group string) (filter.RawAttributes, error) { return filter.RawAttributes{"group": group}, nil },
		CloneMeta:  func(m groupMeta) (groupMeta, error) { return m, nil },
	})
	if err != nil {
		return documents.QuoteReport{}, err
	}
	return hydrator.VerifyQuotes(ctx, documents.QuoteRequest{Read: s.read, Delivered: delivered, Quotes: quotes})
}

// originals serves the exact revisions of one group from the journal.
type originals struct {
	journal *journal
	group   string
}

func (o originals) text(ref source.Reference) (string, bool) {
	text, found := o.journal.retained(ref.Source, ref.Revision, o.group)
	return text, found && originalOf(document{Key: ref.Source, Text: text, Group: o.group}) == ref
}

func (o originals) Describe(ctx context.Context, request source.LookupRequest) ([]source.Descriptor[string], error) {
	var out []source.Descriptor[string]
	for _, ref := range request.References {
		if _, found := o.text(ref); found {
			out = append(out, source.Descriptor[string]{Reference: ref, Access: o.group})
		}
	}
	return out, ctx.Err()
}

func (o originals) Load(
	ctx context.Context, request source.LookupRequest,
) ([]source.Materialized[retrieval.Document[groupMeta]], error) {
	var out []source.Materialized[retrieval.Document[groupMeta]]
	for _, ref := range request.References {
		if text, found := o.text(ref); found {
			out = append(out, source.Materialized[retrieval.Document[groupMeta]]{
				Reference: ref,
				Payload: retrieval.Document[groupMeta]{
					ID:      ref.Artifact,
					Content: text,
					Meta:    groupMeta{Group: o.group},
				},
			})
		}
	}
	return out, ctx.Err()
}
