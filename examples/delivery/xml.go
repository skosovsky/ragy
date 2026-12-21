// Package delivery checks a local XML request after host selection and escaping.
package delivery

import (
	"context"
	"encoding/xml"
	"strings"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

type envelope struct {
	XMLName  xml.Name `xml:"untrusted"`
	RenderID string   `xml:"render,attr"`
	Parts    []part   `xml:"part"`
}

type part struct {
	Index   int    `xml:"index,attr"`
	Content string `xml:",chardata"`
}

func serializeXML(ctx context.Context, id string, texts []string) (string, error) {
	message := envelope{RenderID: id}
	for i, text := range texts {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		message.Parts = append(message.Parts, part{Index: i, Content: text})
	}
	body, err := xml.Marshal(message)
	return string(body), err
}

func decodeXML(ctx context.Context, body string) (retrieval.DeliveryProjection, error) {
	var message envelope
	var p retrieval.DeliveryProjection
	if err := xml.Unmarshal([]byte(body), &message); err != nil {
		return p, ragy.ErrProtocol
	}
	// Accept only this serializer's wire form. Unknown fields and trailing XML
	// would otherwise be silently ignored by encoding/xml.
	canonical, err := xml.Marshal(message)
	if err != nil || string(canonical) != body {
		return p, ragy.ErrProtocol
	}
	p.RenderID = message.RenderID
	var text strings.Builder
	text.WriteString("[untrusted]\n")
	for _, element := range message.Parts {
		if err = ctx.Err(); err != nil {
			return retrieval.DeliveryProjection{}, err
		}
		start := text.Len()
		text.WriteString(element.Content)
		p.Elements = append(
			p.Elements,
			retrieval.DeliveryElement{
				SnippetIndex: element.Index,
				Span:         source.ByteSpan{Start: start, End: text.Len()},
			},
		)
		text.WriteByte('\n')
	}
	p.Text = text.String()
	return p, nil
}
