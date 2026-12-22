// Package ragycontext projects authorized retrieval artifacts into contexty data messages.
package ragycontext

import (
	"context"
	"encoding/json"
	"strings"
	"unicode/utf8"

	"github.com/skosovsky/contexty"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// Limits applies independent caps to decoded text and serialized role/text JSON.
type Limits struct {
	Bytes         int
	Runes         int
	JSONBytes     int
	Tokens        int64
	Tokenizer     string
	MeasureTokens func(context.Context, string) (int64, error)
}

// Options specifies the data envelope and final host measurements.
// Rewrite always invalidates source coordinates, even for unchanged output.
type Options struct {
	MessageID     string
	Role          contexty.Role
	Prefix        string
	Suffix        string
	Rewrite       func(context.Context, string) (string, error)
	TruncateRunes int
	Limits        Limits
}

// Projection holds the model-visible bytes separately from local evidence.
// Spans correspond to artifact snippets in order and address decoded Text.
// Uncertain projections have no spans.
type Projection struct {
	Message   contexty.Message
	Public    string
	Text      string
	Spans     []source.ByteSpan
	Uncertain bool
	Truncated bool
}

// Validate checks the host profile independently of a particular artifact.
func (o Options) Validate() error {
	l := o.Limits
	if strings.TrimSpace(o.MessageID) == "" || !utf8.ValidString(o.MessageID) || !dataRole(o.Role) ||
		!utf8.ValidString(o.Prefix) || !utf8.ValidString(o.Suffix) || o.TruncateRunes < 0 ||
		l.Bytes < 1 || l.Runes < 1 || l.JSONBytes < 1 || l.Tokens < 1 || strings.TrimSpace(l.Tokenizer) == "" || l.MeasureTokens == nil {
		return ragy.ErrInvalidArgument
	}
	return nil
}

func dataRole(role contexty.Role) bool { return role == contexty.RoleUser || role == contexty.RoleTool }

// PublicJSON serializes only a data role and valid decoded text.
func PublicJSON(role contexty.Role, text string) ([]byte, error) {
	if !dataRole(role) || !utf8.ValidString(text) {
		return nil, ragy.ErrInvalidArgument
	}
	return json.Marshal(struct {
		Role contexty.Role `json:"role"`
		Text string        `json:"text"`
	}{role, text})
}

// Build verifies one unchanged renderer output under the original read binding.
// The host must supply its own safe presentation policy and approved artifact.
// Arbitrary metadata is neither accessed nor serialized.
func Build[M any](
	ctx context.Context,
	read access.Binding,
	a retrieval.RetrievalContextArtifact[M],
	o Options,
) (Projection, error) {
	if err := read.Check(ctx); err != nil {
		return Projection{}, err
	}
	p, err := build(ctx, read, a, o)
	if gate := read.Check(ctx); gate != nil {
		return Projection{}, gate
	}
	if err != nil {
		return Projection{}, err
	}
	return p, nil
}

func build[M any](
	ctx context.Context,
	read access.Binding,
	a retrieval.RetrievalContextArtifact[M],
	o Options,
) (Projection, error) {
	if err := o.Validate(); err != nil {
		return Projection{}, err
	}
	p, err := project(ctx, read, a, o)
	if err != nil {
		return Projection{}, err
	}
	l := o.Limits
	if len(p.Text) > l.Bytes || utf8.RuneCountInString(p.Text) > l.Runes {
		return Projection{}, retrieval.ErrArtifactLimit
	}
	public, err := PublicJSON(o.Role, p.Text)
	if err != nil {
		return Projection{}, err
	}
	if len(public) > l.JSONBytes {
		return Projection{}, retrieval.ErrArtifactLimit
	}
	p.Public = string(public)
	if err = read.Check(ctx); err != nil {
		return Projection{}, err
	}
	count, err := l.MeasureTokens(ctx, p.Public)
	if err != nil {
		return Projection{}, err
	}
	if count < 0 {
		return Projection{}, ragy.ErrInvalidArgument
	}
	if count > l.Tokens {
		return Projection{}, retrieval.ErrArtifactLimit
	}
	p.Message = contexty.TextMessage(o.Role, p.Text)
	p.Message.ID = o.MessageID
	return p, nil
}

func project[M any](
	ctx context.Context,
	read access.Binding,
	a retrieval.RetrievalContextArtifact[M],
	o Options,
) (Projection, error) {
	var p Projection
	text := a.RenderedText
	if text == "" || !utf8.ValidString(text) {
		return p, ragy.ErrProtocol
	}
	end := 0
	for _, s := range a.Snippets {
		span := s.RenderedSpan
		if span.Start < end || !span.Matches(text, s.Content) {
			return Projection{}, ragy.ErrProtocol
		}
		end = span.End
		span.Start += len(o.Prefix)
		span.End += len(o.Prefix)
		p.Spans = append(p.Spans, span)
	}
	if o.Rewrite != nil {
		rewritten, err := o.Rewrite(ctx, text)
		if gate := read.Check(ctx); gate != nil {
			return Projection{}, gate
		}
		if err != nil {
			return Projection{}, err
		}
		if !utf8.ValidString(rewritten) {
			return Projection{}, ragy.ErrInvalidArgument
		}
		text = rewritten
		p.Uncertain = true
	}
	p.Text = o.Prefix + text + o.Suffix
	if o.TruncateRunes > 0 && utf8.RuneCountInString(p.Text) > o.TruncateRunes {
		end = 0
		for range o.TruncateRunes {
			_, size := utf8.DecodeRuneInString(p.Text[end:])
			end += size
		}
		p.Text = p.Text[:end]
		p.Truncated = true
		p.Uncertain = true
	}
	if p.Uncertain {
		p.Spans = nil
	}
	return p, nil
}
