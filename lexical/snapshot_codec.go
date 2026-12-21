package lexical

import (
	"context"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/internal/readfailure"
	"github.com/skosovsky/ragy/retrieval"
)

// snapshotCodec is temporary during owned index construction. It is never cached
// or retained in a published snapshot and does not capture authority decisions.
type snapshotCodec[TMeta any] struct {
	ctx   context.Context
	read  access.Binding
	codec retrieval.MetadataEncoder[TMeta]
}

func (c snapshotCodec[TMeta]) Encode(meta TMeta) (filter.RawAttributes, error) {
	if err := c.read.Check(c.ctx); err != nil {
		return nil, err
	}
	attrs, err := c.codec.Encode(meta)
	if gateErr := c.read.Check(c.ctx); gateErr != nil {
		return nil, readfailure.Join(gateErr, err)
	}
	return attrs, readfailure.Projection(c.read, err)
}
