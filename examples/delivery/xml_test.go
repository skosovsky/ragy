package delivery

import (
	"strings"
	"testing"
)

func TestXMLRoundTrip(t *testing.T) {
	// Arrange.
	texts := []string{"Тариф & цена", "Исключение < 5"}
	// Act.
	body, err := serializeXML(t.Context(), "snapshot", texts)
	if err != nil {
		t.Fatal(err)
	}
	p, err := decodeXML(t.Context(), body)
	// Assert.
	if err != nil || !strings.Contains(body, "&amp;") || !strings.Contains(body, "&lt;") || len(p.Elements) != 2 ||
		p.RenderID != "snapshot" {
		t.Fatal(err, body)
	}
	for i, el := range p.Elements {
		if el.SnippetIndex != i || !el.Span.Matches(p.Text, texts[i]) {
			t.Fatal(el)
		}
	}
}
