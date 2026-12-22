package main

import (
	"context"
	"encoding/xml"
	"errors"
	"io"
	"slices"
	"strings"

	"github.com/skosovsky/ragy/chunking"
	"github.com/skosovsky/ragy/retrieval"
)

const (
	blockSeparator = "\n\n"
	pathSeparator  = " > "
)

// heading belongs to the host. The library indexes the text built from it but
// does not store or parse outlines.
type heading struct {
	offset int
	level  int
	title  string
}

// headingPath lists the titles in effect at a byte offset, outermost first.
func headingPath(outline []heading, offset int) string {
	var open []heading
	for _, h := range outline {
		if h.offset > offset {
			break
		}
		open = slices.DeleteFunc(open, func(o heading) bool { return o.level >= h.level })
		open = append(open, h)
	}
	titles := make([]string, len(open))
	for i, h := range open {
		titles[i] = h.title
	}
	return strings.Join(titles, pathSeparator)
}

// markdownOutline takes section starts from the library splitter, so the outline
// and the chunks cannot disagree about a "#" line inside code. The probe line
// before the text makes every later section start with a heading.
func markdownOutline(ctx context.Context, text string) ([]heading, error) {
	const probe = "-\n"
	whole, err := chunking.NewRecursive[struct{}](len(probe)+len(text), 0, nil)
	if err != nil {
		return nil, err
	}
	splitter, err := chunking.NewMarkdown(whole)
	if err != nil {
		return nil, err
	}
	sections, err := splitter.Split(ctx, retrieval.Document[struct{}]{ID: "outline", Content: probe + text})
	if err != nil {
		return nil, err
	}
	out := make([]heading, 0, len(sections)-1)
	for _, section := range sections[1:] {
		line := section.Content
		if end := strings.IndexAny(line, "\r\n"); end >= 0 {
			line = line[:end]
		}
		title := strings.TrimLeft(line, "#")
		out = append(out, heading{
			offset: section.InputSpan.Start - len(
				probe,
			),
			level: len(line) - len(title),
			title: strings.TrimSpace(title),
		})
	}
	return out, nil
}

// htmlBlocks collects retained text and headings from the HTML subset used by
// this dataset: headings and paragraphs with inline tags.
type htmlBlocks struct {
	text    strings.Builder
	outline []heading
	name    string
	content strings.Builder
}

// htmlText fails on text outside a supported block instead of losing it.
func htmlText(page string) (string, []heading, error) {
	decoder := xml.NewDecoder(strings.NewReader(page))
	var b htmlBlocks
	for {
		token, err := decoder.Token()
		if errors.Is(err, io.EOF) {
			return b.text.String(), b.outline, nil
		}
		if err != nil {
			return "", nil, err
		}
		switch t := token.(type) {
		case xml.StartElement:
			if b.name == "" && blockLevel(t.Name.Local) >= 0 {
				b.name = t.Name.Local
				b.content.Reset()
			}
		case xml.CharData:
			if b.name == "" && strings.TrimSpace(string(t)) != "" {
				return "", nil, errors.New("html text outside a supported block")
			}
			b.content.Write(t)
		case xml.EndElement:
			if t.Name.Local == b.name {
				b.close()
			}
		}
	}
}

func (b *htmlBlocks) close() {
	if b.text.Len() > 0 {
		b.text.WriteString(blockSeparator)
	}
	value := strings.TrimSpace(b.content.String())
	if level := blockLevel(b.name); level > 0 {
		b.outline = append(b.outline, heading{offset: b.text.Len(), level: level, title: value})
	}
	b.text.WriteString(value)
	b.name = ""
}

// blockLevel returns 1 to 6 for a heading, 0 for a paragraph and -1 otherwise.
func blockLevel(name string) int {
	if name == "p" {
		return 0
	}
	if len(name) == len("h1") && name[0] == 'h' && name[1] >= '1' && name[1] <= '6' {
		return int(name[1] - '0')
	}
	return -1
}
