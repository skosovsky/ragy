package chunking

import (
	"context"
	"strings"

	"github.com/skosovsky/ragy/source"
)

const (
	maxMarkdownIndent = 3
	maxHeadingLevel   = 6
	minFenceLength    = 3
	markdownBlank     = " \t"
)

// markdownRanges covers text with consecutive sections. A section starts at an
// ATX heading outside a fenced code block. The package README lists the supported
// subset; other Markdown constructs do not affect boundaries.
func markdownRanges(ctx context.Context, text string) ([]source.ByteSpan, error) {
	var out []source.ByteSpan
	open := noFence()
	start := 0
	for cursor := 0; cursor < len(text); {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		line, next := markdownLine(text, cursor)
		switch {
		case open.length > 0:
			if open.closedBy(line) {
				open = noFence()
			}
		case isHeading(line):
			if cursor > start {
				out = append(out, source.ByteSpan{Start: start, End: cursor})
				start = cursor
			}
		default:
			open = openFence(line)
		}
		cursor = next
	}
	if start < len(text) {
		out = append(out, source.ByteSpan{Start: start, End: len(text)})
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// markdownLine returns the line at start without its LF, CRLF or CR ending and
// the offset of the following line.
func markdownLine(text string, start int) (string, int) {
	length := strings.IndexAny(text[start:], "\r\n")
	if length < 0 {
		return text[start:], len(text)
	}
	end := start + length
	if strings.HasPrefix(text[end:], "\r\n") {
		return text[start:end], end + len("\r\n")
	}
	return text[start:end], end + 1
}

// markdownRun removes an allowed indent and counts the leading marker bytes.
// A tab reaches column four, so it is never an allowed indent.
func markdownRun(line string, marker byte) (int, string) {
	body := strings.TrimLeft(line, " ")
	if len(line)-len(body) > maxMarkdownIndent {
		return 0, ""
	}
	rest := strings.TrimLeft(body, string(marker))
	return len(body) - len(rest), rest
}

func isHeading(line string) bool {
	level, rest := markdownRun(line, '#')
	return level > 0 && level <= maxHeadingLevel && (rest == "" || strings.ContainsRune(markdownBlank, rune(rest[0])))
}

// codeFence describes the open fenced block. Zero length means no open block.
type codeFence struct {
	marker byte
	length int
}

func noFence() codeFence { return codeFence{marker: 0, length: 0} }

func openFence(line string) codeFence {
	for _, marker := range []byte{'`', '~'} {
		length, info := markdownRun(line, marker)
		// A backtick in the info string means inline code, not a block.
		if length >= minFenceLength && (marker != '`' || !strings.Contains(info, "`")) {
			return codeFence{marker: marker, length: length}
		}
	}
	return noFence()
}

func (f codeFence) closedBy(line string) bool {
	length, rest := markdownRun(line, f.marker)
	return length >= f.length && strings.Trim(rest, markdownBlank) == ""
}
