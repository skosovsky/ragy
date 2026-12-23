package tablecells

import (
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"strings"
	"unicode/utf8"

	"github.com/skosovsky/ragy/source"
)

// csvShape names the columns of one ledger export.
type csvShape struct {
	Comma        rune
	Branch       string
	Period       string
	Article      string
	Measure      string
	Amount       string
	BlankMessage string
}

// csvField is a decoded field with the byte range it occupies in the file,
// quotes included.
type csvField struct {
	text string
	span source.ByteSpan
}

// csvValues returns one value per record of the retained original text. The range
// of every field comes from the parser position, never from a search for its text:
// equal amounts in different records stay apart.
func csvValues(ref source.Reference, data string, shape csvShape) ([]value, error) {
	if !utf8.ValidString(data) || strings.HasPrefix(data, "\ufeff") {
		return nil, fmt.Errorf("%w: not UTF-8 without a byte order mark", errTable)
	}
	records, err := csvRecords(data, shape.Comma)
	if err != nil {
		return nil, err
	}
	if len(records) < 2 {
		return nil, fmt.Errorf("%w: no records", errTable)
	}
	columns := make([]int, 0, 5) //nolint:mnd // branch, period, measure, article, amount
	for _, name := range []string{shape.Branch, shape.Period, shape.Measure, shape.Article, shape.Amount} {
		column, findErr := csvColumn(records[0], name)
		if findErr != nil {
			return nil, findErr
		}
		columns = append(columns, column)
	}
	values := make([]value, 0, len(records)-1)
	for _, record := range records[1:] {
		v, valueErr := csvValue(ref, data, shape, records[0], record, columns)
		if valueErr != nil {
			return nil, valueErr
		}
		values = append(values, v)
	}
	return values, nil
}

func csvRecords(data string, comma rune) ([][]csvField, error) {
	lines := []int{0}
	for i := range len(data) {
		if data[i] == '\n' {
			lines = append(lines, i+1)
		}
	}
	reader := csv.NewReader(strings.NewReader(data))
	reader.Comma = comma
	var records [][]csvField
	for {
		texts, err := reader.Read()
		if errors.Is(err, io.EOF) {
			return records, nil
		}
		if err != nil {
			// The parser error may quote the file, so only its class goes on.
			return nil, fmt.Errorf("%w: malformed CSV", errTable)
		}
		record := make([]csvField, len(texts))
		end := int(reader.InputOffset())
		end = len(strings.TrimSuffix(strings.TrimSuffix(data[:end], "\n"), "\r"))
		for i := len(texts) - 1; i >= 0; i-- {
			line, column := reader.FieldPos(i)
			start := lines[line-1] + column - 1
			record[i] = csvField{text: texts[i], span: source.ByteSpan{Start: start, End: end}}
			end = start - utf8.RuneLen(comma)
		}
		records = append(records, record)
	}
}

func csvColumn(header []csvField, name string) (int, error) {
	found := -1
	for i, field := range header {
		if field.text != name {
			continue
		}
		if found >= 0 {
			return 0, fmt.Errorf("%w: column is repeated", errTable)
		}
		found = i
	}
	if found < 0 {
		return 0, fmt.Errorf("%w: column is absent", errTable)
	}
	return found, nil
}

func csvValue(
	ref source.Reference, data string, shape csvShape, header, record []csvField, columns []int,
) (value, error) {
	branch, period, measure := record[columns[0]], record[columns[1]], record[columns[2]]
	article, amount := record[columns[3]], record[columns[4]]
	parts := make([]source.MappedText, 0, len(columns)+1)
	for _, label := range []csvField{header[columns[4]], branch, period, measure, article} {
		if label.text == "" {
			return value{}, fmt.Errorf("%w: unnamed record", errTable)
		}
		part, err := csvText(ref, data, label)
		if err != nil {
			return value{}, err
		}
		parts = append(parts, part)
	}
	out := value{
		Branch: branch.text, Article: article.text, Period: period.text, Measure: measure.text,
		State: filled, Text: amount.text, Location: csvLocation(ref, amount.span), Evidence: source.MappedText{},
	}
	var part source.MappedText
	var err error
	if amount.text == "" {
		// An empty field may have an empty range, so the whole record supports the gap.
		out.State = blank
		out.Location = csvLocation(ref, source.ByteSpan{
			Start: record[0].span.Start, End: record[len(record)-1].span.End,
		})
		part, err = source.DerivedText(shape.BlankMessage, []source.Locator{out.Location})
	} else {
		part, err = csvText(ref, data, amount)
	}
	if err != nil {
		return value{}, err
	}
	out.Evidence, err = joinSameRevision(append(parts, part)...)
	return out, err
}

// csvText keeps the verbatim right only for a field equal to its bytes in the file.
// Unquoting changes the text, so such a field keeps the support alone.
func csvText(ref source.Reference, data string, field csvField) (source.MappedText, error) {
	location := csvLocation(ref, field.span)
	if data[field.span.Start:field.span.End] == field.text {
		return source.OriginalText(location, data)
	}
	return source.DerivedText(field.text, []source.Locator{location})
}

func csvLocation(ref source.Reference, span source.ByteSpan) source.Locator {
	return source.Locator{Reference: ref, Kind: source.TextLocation, Span: span}
}
