package main

import (
	"slices"
	"strings"
	"unicode"

	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
	"github.com/skosovsky/ragy/retrieval"
)

// predicate is a host rule for one Russian dataset. A question term matches a
// document term when they are equal, or share Prefix leading letters. Shared
// counts distinct question terms found in one document.
type predicate struct {
	Shared int `json:"shared_terms"`
	Prefix int `json:"prefix_letters"`
}

func stopWord(word string) bool {
	switch word {
	case "и", "в", "во", "на", "не", "ли", "за", "по", "к", "с", "со", "у", "о", "от", "до", "для", "из", "или",
		"что", "как", "какой", "какая", "какие", "каким", "какое", "каком", "какую", "сколько", "кто", "где", "когда",
		"чем", "это", "она", "он", "они", "неё", "нее", "после", "перед", "при", "вместо", "можно", "нужно", "нужен", "есть", "будет":
		return true
	}
	return false
}

func terms(text string) []string {
	parts := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
	out := []string{}
	for _, part := range parts {
		if !stopWord(part) && !slices.Contains(out, part) {
			out = append(out, part)
		}
	}
	return out
}

func (p predicate) same(a, b string) bool {
	if a == b {
		return true
	}
	left, right := []rune(a), []rune(b)
	return p.Prefix > 0 && len(left) >= p.Prefix && len(right) >= p.Prefix &&
		slices.Equal(left[:p.Prefix], right[:p.Prefix])
}

// sufficient is a local admission rule, not proof that the text answers.
func (p predicate) sufficient(question string, docs []retrieval.Document[task19.Meta]) bool {
	asked := terms(question)
	return slices.ContainsFunc(docs, func(d retrieval.Document[task19.Meta]) bool {
		found, shared := terms(d.Content), 0
		for _, term := range asked {
			if slices.ContainsFunc(found, func(other string) bool { return p.same(term, other) }) {
				shared++
			}
		}
		return shared >= p.Shared
	})
}

// assess judges only documents that can be sent, not every candidate.
func (p predicate) assess(question string, docs []retrieval.Document[task19.Meta]) string {
	return task19.StateOf(len(docs), p.sufficient(question, docs[:min(task19.TopK, len(docs))]))
}
