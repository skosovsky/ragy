package delivery

import (
	"context"
	"errors"
	"io"
	"strconv"
	"strings"

	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
)

const messageRuneLimit = 1000

type metadata struct {
	Page string
	URI  string
}

func options(
	required map[string][]retrieval.DeliveryPart,
	mergePages bool,
) retrieval.DeliveryOptions[string, metadata] {
	return retrieval.DeliveryOptions[string, metadata]{
		Required: required,
		Select: func(ctx context.Context, docs []retrieval.Document[metadata]) ([]int, error) {
			seen := make(map[string]bool)
			var selected []int
			for i, doc := range docs {
				key := doc.Meta.Page
				if strings.HasPrefix(doc.Meta.URI, "message://") || !mergePages {
					key = doc.Meta.URI
				}
				if !seen[key] {
					selected = append(selected, i)
					seen[key] = true
				}
			}
			return selected, ctx.Err()
		},
		Render: retrieval.ArtifactRenderOptions[metadata]{
			Resource:  retrieval.RuneResource(messageRuneLimit),
			CloneMeta: func(m metadata) (metadata, error) { return m, nil },
			DedupKey: func(d retrieval.Document[metadata]) string {
				return strconv.Quote(d.ID) + ":" + strconv.Quote(d.Content)
			},
		},
		Serialize: serializeXML,
		Decode:    decodeXML,
	}
}

var errIncomplete = errors.New("required evidence not confirmed")

// The host uses the same binding for search, rendering and final delivery.
// Only an immutable, fully checked request enters the local receiver. The
// returned decoded projection is the only basis for later quote verification.
func send(
	ctx context.Context,
	read access.Binding,
	search func(context.Context) (retrieval.ResultSet[metadata], error),
	o retrieval.DeliveryOptions[string, metadata],
	receive func(io.Reader) error,
) (retrieval.DeliveredText, error) {
	var none retrieval.DeliveredText
	if err := read.Check(ctx); err != nil {
		return none, err
	}
	rs, err := search(ctx)
	if err != nil {
		return none, err
	}
	report, err := retrieval.CheckDelivery(ctx, read, rs, o)
	if err != nil {
		return none, err
	}
	for _, group := range report.Groups {
		if group.State != retrieval.DeliveryConfirmed {
			return none, errIncomplete
		}
	}
	body := strings.NewReader(report.Body)
	if err = read.Check(ctx); err != nil {
		return none, err
	}
	if err = receive(body); err != nil {
		return none, err
	}
	return report.Delivered, nil
}
