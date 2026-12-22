package main

import (
	"context"
	"errors"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/chunking"
	"github.com/skosovsky/ragy/documents"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const (
	rule   = "Лодку можно вернуть в любом пункте города до девяти вечера."
	caveat = "Исключение: моторную лодку принимает только пункт выдачи."
	member = "alice"
)

func fill(word string) string { return strings.TrimSpace(strings.Repeat(word+" ", 14)) }

// guide holds a rule and, in the next paragraph and chunk, its exception.
func guide() rentalDocument {
	return rentalDocument{
		ID: "guide", Revision: "r1", Scope: publicScope, Format: formatMarkdown,
		Text: "# Лодки\n\n" + fill("вступление") + "\n\n## Возврат\n\n" + rule + " " + fill("причал") + "\n\n" +
			caveat + " " + fill("мотор") + "\n\n## Прочее\n\n" + fill("хвост") + "\n",
	}
}

func note(id, scope, word string) rentalDocument {
	return rentalDocument{
		ID: id, Revision: "r1", Scope: scope, Format: formatMarkdown, Text: "# " + id + "\n\n" + fill(word) + "\n",
	}
}

func testHost(t *testing.T, docs ...rentalDocument) *host {
	t.Helper()
	h, err := newHost(t.Context(), docs)
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func testBinding(t *testing.T, h *host, scope string, authority access.AuthorityFunc) access.Binding {
	t.Helper()
	read, err := h.bind(scope, authority)
	if err != nil {
		t.Fatal(err)
	}
	return read
}

func chunkWith(t *testing.T, h *host, id, text string) hit {
	t.Helper()
	i := slices.IndexFunc(
		h.chunks[id],
		func(c chunking.Chunk[struct{}]) bool { return strings.Contains(c.Content, text) },
	)
	if i < 0 {
		t.Fatalf("no chunk of %s contains %q", id, text)
	}
	return hit{Document: id, Chunk: i}
}

func guideParts() []rentalPart {
	return []rentalPart{
		{ID: "p1", Kind: "rule", Document: "guide", Excerpt: rule},
		{ID: "p2", Kind: "caveat", Document: "guide", Excerpt: caveat},
	}
}

func states(a assembled) []string {
	out := []string{}
	for _, p := range partStates(a, guideParts()) {
		out = append(out, p.State)
	}
	return out
}

func TestNeighborWindowAddsNextParagraphOnce(t *testing.T) {
	// Arrange. The rule and its exception are in different chunks, both found.
	h := testHost(t, guide())
	first, second := chunkWith(t, h, "guide", rule), chunkWith(t, h, "guide", caveat)
	if second.Chunk != first.Chunk+1 {
		t.Fatalf("fixture chunks %v %v", first, second)
	}
	read := testBinding(t, h, member, allow)
	a := assembler{host: h, read: read, parts: guideParts()}
	// Act.
	single, singleErr := a.assemble(t.Context(), []hit{first}, expandNone)
	window, windowErr := a.assemble(t.Context(), []hit{first}, expandNeighbors)
	both, bothErr := a.assemble(t.Context(), []hit{first, second}, expandNeighbors)
	// Assert.
	if err := errors.Join(singleErr, windowErr, bothErr); err != nil {
		t.Fatal(err)
	}
	if got := states(single); !slices.Equal(got, []string{"confirmed", "missing"}) {
		t.Fatalf("single: %v", got)
	}
	chunks := h.chunks["guide"]
	want := source.ByteSpan{
		Start: chunks[first.Chunk-1].InputSpan.Start, End: chunks[first.Chunk+1].InputSpan.End,
	}
	if got := states(window); !slices.Equal(got, []string{"confirmed", "confirmed"}) ||
		len(window.windows) != 1 || window.windows[0].Span != want {
		t.Fatalf("window: %v %v, want %v", got, window.windows, want)
	}
	// The second hit only extends the same window to its own next neighbor.
	want.End = chunks[second.Chunk+1].InputSpan.End
	if len(both.windows) != 1 || both.windows[0].Span != want || strings.Count(both.report.Body, caveat) != 1 {
		t.Fatalf("overlap: %v", both.windows)
	}
	failed, err := verify(t.Context(), h, read, both, guideParts())
	if err != nil || failed != 0 {
		t.Fatalf("quotes: %d %v", failed, err)
	}
}

func TestRepeatedHitCostsNothing(t *testing.T) {
	// Arrange.
	h := testHost(t, guide())
	found := chunkWith(t, h, "guide", rule)
	a := assembler{host: h, read: testBinding(t, h, member, allow)}
	// Act.
	once, onceErr := a.assemble(t.Context(), []hit{found}, expandParent)
	twice, twiceErr := a.assemble(t.Context(), []hit{found, chunkWith(t, h, "guide", caveat)}, expandParent)
	// Assert. The parent already holds the second chunk.
	if err := errors.Join(onceErr, twiceErr); err != nil {
		t.Fatal(err)
	}
	if once.report.Used != twice.report.Used || twice.checks != 1 || twice.lookups != 1 || len(twice.windows) != 1 {
		t.Fatalf("%d %d checks=%d lookups=%d", once.report.Used, twice.report.Used, twice.checks, twice.lookups)
	}
}

func TestMergeJoinsOnlyOverlappingRangesOfOneDocument(t *testing.T) {
	span := func(doc string, start, end int) window {
		return window{Document: doc, Span: source.ByteSpan{Start: start, End: end}}
	}
	start := []window{span("a", 0, 10), span("b", 0, 10), span("a", 20, 30)}
	for name, tc := range map[string]struct {
		next window
		want []window
	}{
		"gap":    {span("a", 11, 19), append(slices.Clone(start), span("a", 11, 19))},
		"touch":  {span("a", 10, 15), []window{span("a", 0, 15), start[1], start[2]}},
		"bridge": {span("a", 5, 25), []window{span("a", 0, 30), start[1]}},
		"inside": {span("a", 22, 25), start},
		"later":  {span("a", 30, 31), []window{start[0], start[1], span("a", 20, 31)}},
		"other":  {span("c", 5, 25), append(slices.Clone(start), span("c", 5, 25))},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			got := merge(start, tc.next)
			// Assert.
			if !slices.Equal(got, tc.want) {
				t.Fatalf("got %v, want %v", got, tc.want)
			}
		})
	}
}

func TestExpansionFallsBackToFoundChunkAtLimit(t *testing.T) {
	// Arrange. The complete parent does not fit the request.
	long := guide()
	long.Text += "\n## Ещё\n\n" + fill(
		"запас",
	) + "\n\n" + fill(
		"остаток",
	) + "\n\n" + fill(
		"конец",
	) + "\n\n" + fill(
		"приложение",
	) + "\n"
	h := testHost(t, long)
	found := chunkWith(t, h, "guide", rule)
	a := assembler{host: h, read: testBinding(t, h, member, allow), parts: guideParts()}
	// Act.
	got, err := a.assemble(t.Context(), []hit{found}, expandParent)
	// Assert.
	if err != nil || len(long.Text) <= requestBytes || len(got.windows) != 1 ||
		got.windows[0].Span != h.chunks["guide"][found.Chunk].InputSpan || got.report.Used > requestBytes {
		t.Fatalf("%v %v used=%d", err, got.windows, got.report.Used)
	}
	if !slices.Equal(states(got), []string{"confirmed", "missing"}) {
		t.Fatalf("parts %v", states(got))
	}
}

func TestParentLimitKeepsLaterSourcesSingle(t *testing.T) {
	// Arrange.
	h := testHost(t, note("a", publicScope, "один"), note("b", publicScope, "два"), guide())
	found := chunkWith(t, h, "guide", rule)
	a := assembler{host: h, read: testBinding(t, h, member, allow)}
	// Act.
	got, err := a.assemble(t.Context(), []hit{{Document: "a"}, {Document: "b"}, found}, expandParent)
	// Assert.
	if err != nil || len(got.windows) != 3 || got.windows[0].Span.End != len(h.store["a"].text) ||
		got.windows[2].Span != h.chunks["guide"][found.Chunk].InputSpan {
		t.Fatalf("%v %v", err, got.windows)
	}
}

// faultyStore changes what the retained storage returns after indexing.
type faultyStore struct {
	memoryStore

	describe func(source.LookupRequest, []source.Descriptor[string]) []source.Descriptor[string]
	load     func([]source.Materialized[retrieval.Document[chunkMeta]])
	loaded   int
}

func (f *faultyStore) Describe(
	ctx context.Context,
	r source.LookupRequest,
) ([]source.Descriptor[string], error) {
	out, err := f.memoryStore.Describe(ctx, r)
	if f.describe != nil {
		out = f.describe(r, out)
	}
	return out, err
}

func (f *faultyStore) Load(
	ctx context.Context,
	r source.LookupRequest,
) ([]source.Materialized[retrieval.Document[chunkMeta]], error) {
	f.loaded++
	out, err := f.memoryStore.Load(ctx, r)
	if f.load != nil {
		f.load(out)
	}
	return out, err
}

func withStore(t *testing.T, h *host, store *faultyStore) {
	t.Helper()
	store.memoryStore = memoryStore(h.store)
	var err error
	if h.reader, err = newReader(h.schema, store); err != nil {
		t.Fatal(err)
	}
}

// A refused source gives no text, is reported and does not hide the others.
func TestParentRefusalExcludesOnlyThatSource(t *testing.T) {
	secret := note("secret", "team-b", "тайна")
	for name, change := range map[string]func(source.LookupRequest, []source.Descriptor[string]) []source.Descriptor[string]{
		"denied": nil,
		"absent": func(r source.LookupRequest, d []source.Descriptor[string]) []source.Descriptor[string] {
			if r.References[0].Artifact == "secret" {
				return nil
			}
			return d
		},
	} {
		t.Run(name, func(t *testing.T) {
			for _, mode := range []expansion{expandNone, expandNeighbors, expandParent} {
				// Arrange. A stale index still points to the refused source.
				h := testHost(t, secret, guide())
				store := &faultyStore{describe: change}
				withStore(t, h, store)
				scope := member
				if change != nil {
					scope = "team-b"
				}
				a := assembler{host: h, read: testBinding(t, h, scope, allow), parts: guideParts()}
				hits := []hit{{Document: "secret"}, chunkWith(t, h, "guide", rule)}
				// Act.
				got, err := a.assemble(t.Context(), hits, mode)
				// Assert.
				if err != nil || !slices.Equal(got.missing, []string{"secret"}) || len(got.windows) != 1 ||
					got.windows[0].Document != "guide" || strings.Contains(got.report.Body, "тайна") || store.loaded != 1 {
					t.Fatalf("%s: %v missing=%v windows=%v loads=%d", mode, err, got.missing, got.windows, store.loaded)
				}
			}
		})
	}
}

func TestStoredRevisionIsNeverReplaced(t *testing.T) {
	next := func(ref source.Reference) source.Reference { ref.Revision = "r2"; return ref }
	for name, store := range map[string]*faultyStore{
		"catalog": {describe: func(_ source.LookupRequest, d []source.Descriptor[string]) []source.Descriptor[string] {
			d[0].Reference = next(d[0].Reference)
			return d
		}},
		"loader": {load: func(d []source.Materialized[retrieval.Document[chunkMeta]]) {
			d[0].Reference = next(d[0].Reference)
		}},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			h := testHost(t, guide())
			withStore(t, h, store)
			a := assembler{host: h, read: testBinding(t, h, member, allow)}
			// Act.
			got, err := a.assemble(t.Context(), []hit{chunkWith(t, h, "guide", rule)}, expandParent)
			// Assert.
			if !errors.Is(err, ragy.ErrProtocol) || got.windows != nil || got.report.Body != "" {
				t.Fatalf("%v %+v", err, got)
			}
		})
	}
}

func revokeAfter(limit int) access.AuthorityFunc {
	seen := 0
	return func(context.Context, access.Snapshot) error {
		if seen++; seen > limit {
			return errors.New("revoked")
		}
		return nil
	}
}

// Revocation is checked at every authority call of a complete attempt.
func TestRevocationAndCancellationReturnNoEvidence(t *testing.T) {
	h := testHost(t, guide(), note("extra", publicScope, "лодку"))
	q := rentalQuery{ID: "q", Scope: member, Text: "вернуть лодку", Parts: guideParts()}
	for _, profile := range profiles() {
		t.Run(profile, func(t *testing.T) {
			// Arrange.
			calls := 0
			counted := h.answer(
				t.Context(),
				q,
				profile,
				func(context.Context, access.Snapshot) error { calls++; return nil },
			)
			if counted.Outcome != outcomeComplete || calls == 0 {
				t.Fatalf("%+v", counted)
			}
			for limit := range calls {
				// Act.
				got := h.answer(t.Context(), q, profile, revokeAfter(limit))
				// Assert.
				want := row{
					Query:   "q",
					Profile: profile,
					Outcome: outcomeFailed,
					Error:   got.Error,
					Elapsed: got.Elapsed,
				}
				if got.Error == "" || !reflect.DeepEqual(got, want) {
					t.Fatalf("after %d of %d checks: %+v", limit, calls, got)
				}
			}
			canceled, cancel := context.WithCancel(t.Context())
			cancel()
			if got := h.answer(canceled, q, profile, allow); got.Outcome != outcomeFailed || got.Windows != nil {
				t.Fatalf("canceled: %+v", got)
			}
		})
	}
}

// The last check must not leave windows or a body next to its error.
func TestAssembleReturnsNothingAfterAnyRevocation(t *testing.T) {
	h := testHost(t, guide())
	hits := []hit{chunkWith(t, h, "guide", rule)}
	for _, mode := range []expansion{expandNone, expandNeighbors, expandParent} {
		for limit := 1; ; limit++ {
			// Arrange.
			a := assembler{host: h, read: testBinding(t, h, member, revokeAfter(limit)), parts: guideParts()}
			// Act.
			got, err := a.assemble(t.Context(), hits, mode)
			if err == nil {
				break
			}
			// Assert.
			if limit > 1000 || !reflect.DeepEqual(got, assembled{}) {
				t.Fatalf(
					"%s after %d checks: %d windows, %d bytes",
					mode,
					limit,
					len(got.windows),
					len(got.report.Body),
				)
			}
		}
	}
}

func TestHitOutsideLimitIsCounted(t *testing.T) {
	// Arrange. The first parent takes most of the request.
	long := guide()
	long.Text += "\n" + fill("остаток") + "\n"
	h := testHost(t, long, note("a", publicScope, "велосипед"), note("b", publicScope, "велосипед"))
	hits := []hit{chunkWith(t, h, "guide", rule), {Document: "a"}, {Document: "b"}}
	// Act.
	got, err := assembler{host: h, read: testBinding(t, h, member, allow)}.assemble(t.Context(), hits, expandParent)
	// Assert.
	if err != nil || got.skipped != 1 || len(got.windows) != 2 || got.report.Used > requestBytes {
		t.Fatalf("%v skipped=%d used=%d windows=%v", err, got.skipped, got.report.Used, got.windows)
	}
}

// The storage changes the text between assembly and verification.
func TestRowCountsUnconfirmedQuotes(t *testing.T) {
	// Arrange.
	h := testHost(t, guide())
	store := &faultyStore{}
	store.load = func(d []source.Materialized[retrieval.Document[chunkMeta]]) {
		if store.loaded > 1 {
			d[0].Payload.Content = strings.ReplaceAll(d[0].Payload.Content, "Лодку", "Каюту")
		}
	}
	withStore(t, h, store)
	q := rentalQuery{ID: "q", Scope: member, Text: "вернуть лодку", Parts: guideParts()}
	// Act.
	got := h.answer(t.Context(), q, profileSingle, allow)
	// Assert.
	if got.Outcome != outcomeComplete || got.FalseQuotes == 0 || summarize([]row{got}).FalseQuotes != got.FalseQuotes {
		t.Fatalf("%+v", got)
	}
	if n := h.violations(got.Windows, member); n != 0 {
		t.Fatalf("public windows counted: %d", n)
	}
	hidden := testHost(t, note("secret", "team-b", "тайна"))
	if n := hidden.violations([]window{{Document: "secret"}}, member); n != 1 {
		t.Fatalf("hidden window counted %d times", n)
	}
}

// The heading is searchable but the delivered request holds only original text.
func TestHeadingPathIsIndexedButNotQuoted(t *testing.T) {
	page := rentalDocument{
		ID: "page", Revision: "r1", Scope: publicScope, Format: formatHTML,
		Text: "<html><body><h1>Лодки</h1><h2>Страховка</h2><p>" + fill("покрытие") + "</p><p>" + rule + " " +
			fill("берег") + "</p></body></html>",
	}
	notes := rentalDocument{
		ID: "notes", Revision: "r1", Scope: publicScope, Format: formatMarkdown,
		Text: "# Лодки\n\n## Страховка\n\n" + fill("покрытие") + "\n\n" + rule + " " + fill("берег") + "\n",
	}
	for _, doc := range []rentalDocument{page, notes} {
		t.Run(doc.Format, func(t *testing.T) {
			// Arrange.
			h := testHost(t, doc)
			found := chunkWith(t, h, doc.ID, rule)
			read := testBinding(t, h, member, allow)
			// Act.
			plain, plainErr := h.project(doc.ID, chunking.OriginalIndexText[struct{}])
			withPath, pathErr := h.project(doc.ID, withHeadingPath)
			built, buildErr := assembler{host: h, read: read}.assemble(t.Context(), []hit{found}, expandNone)
			// Assert.
			if err := errors.Join(plainErr, pathErr, buildErr); err != nil {
				t.Fatal(err)
			}
			a, b := plain[found.Chunk], withPath[found.Chunk]
			if b.Meta.IndexText != "Лодки > Страховка\n"+a.Meta.IndexText || a.Content != b.Content ||
				a.Meta.IndexText != a.Content || b.SourceMapping.Text() != b.Content {
				t.Fatalf("%q %q", a.Meta.IndexText, b.Meta.IndexText)
			}
			if strings.Contains(built.report.Body, "Страховка") {
				t.Fatal("heading path delivered")
			}
			title := documents.Quote{Span: source.ByteSpan{End: len("Страховка")}, Text: "Страховка"}
			checked, err := h.reader.VerifyQuotes(t.Context(), documents.QuoteRequest{
				Read: read, Delivered: built.report.Delivered, Quotes: []documents.Quote{title},
			})
			if err != nil || checked.Results[0].Verified {
				t.Fatalf("heading quoted: %v %+v", err, checked)
			}
		})
	}
}

func TestOutlines(t *testing.T) {
	// Arrange.
	const text = "# A\n\n```\n# код\n```\n\n## B\r\ntext\n\n### C\n\n## D\n\n# E\n"
	// Act.
	outline, err := markdownOutline(t.Context(), text)
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	paths := []string{}
	for _, h := range outline {
		paths = append(paths, headingPath(outline, h.offset))
	}
	if !slices.Equal(paths, []string{"A", "A > B", "A > B > C", "A > D", "E"}) {
		t.Fatalf("%q", paths)
	}
	if headingPath(outline[1:], 0) != "" {
		t.Fatal("path before the first heading")
	}
	page, headings, err := htmlText("<body><h1>A &amp; B</h1>\n<p>один <b>два</b></p></body>")
	if err != nil || page != "A & B\n\nодин два" || len(headings) != 1 || headings[0] != (heading{0, 1, "A & B"}) {
		t.Fatalf("%v %q %v", err, page, headings)
	}
	for _, broken := range []string{"<body>текст<p>a</p></body>", "<body><p>a</body>"} {
		if got, _, brokenErr := htmlText(broken); brokenErr == nil || got != "" {
			t.Fatalf("accepted %q as %q", broken, got)
		}
	}
}

// Statistics and results of a reader do not depend on documents hidden from them.
func TestSearchIgnoresHiddenDocuments(t *testing.T) {
	// Arrange.
	h := testHost(t, note("secret", "team-b", "лодка"), note("open", publicScope, "лодка"))
	q := rentalQuery{
		ID:    "q",
		Scope: member,
		Text:  "лодка",
		Parts: []rentalPart{{ID: "p", Document: "open", Excerpt: "x"}},
	}
	for _, profile := range profiles() {
		// Act.
		got := h.answer(t.Context(), q, profile, allow)
		// Assert.
		if got.Outcome != outcomeComplete || !slices.Equal(got.Hits, []hit{{Document: "open"}}) ||
			got.AccessViolations != 0 {
			t.Fatalf("%s: %+v", profile, got)
		}
	}
}

func TestDatasetRejectsAmbiguousParts(t *testing.T) {
	// Arrange.
	h := testHost(t, guide(), note("secret", "team-b", "тайна"))
	valid := rentalQuery{ID: "q", Scope: member, Text: "q", Parts: guideParts()}
	if err := checkParts(h.store, []rentalQuery{valid}); err != nil {
		t.Fatal(err)
	}
	part := func(doc, text string) rentalQuery {
		return rentalQuery{ID: "q", Scope: member, Parts: []rentalPart{{ID: "p", Document: doc, Excerpt: text}}}
	}
	for name, queries := range map[string][]rentalQuery{
		"absent":          {part("guide", "нет такого")},
		"repeated":        {part("guide", "причал")},
		"empty":           {part("guide", "")},
		"unknown source":  {part("other", rule)},
		"hidden source":   {part("secret", "# secret")},
		"no parts":        {{ID: "q", Scope: member}},
		"duplicate query": {valid, valid},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			err := checkParts(h.store, queries)
			// Assert.
			if err == nil {
				t.Fatal("accepted")
			}
		})
	}
}

func TestDecisionNeedsEveryPromotionRule(t *testing.T) {
	mk := func(profile string, parts ...string) []row {
		out := []row{}
		for i, state := range parts {
			out = append(out, row{
				Query: strconv.Itoa(i), Profile: profile, Outcome: outcomeComplete,
				Parts: []partState{{ID: "p", Kind: "caveat", State: state}},
			})
		}
		return out
	}
	base := mk(profileSingle, "confirmed", "missing")
	failed := mk("x", "confirmed", "confirmed")
	failed[0] = row{Query: "0", Profile: "x", Outcome: outcomeFailed}
	falseQuote := mk("x", "confirmed", "confirmed")
	falseQuote[0].FalseQuotes = 1
	hidden := mk("x", "confirmed", "confirmed")
	hidden[0].AccessViolations = 1
	full := mk(profileSingle, "confirmed", "confirmed")
	if got := decide(full, mk("x", "confirmed", "confirmed")); got.Promote || len(got.Reasons) != 1 {
		t.Fatalf("equal result promoted: %+v", got)
	}
	for name, tc := range map[string]struct {
		candidate []row
		want      bool
	}{
		"all rules":     {mk("x", "confirmed", "confirmed"), true},
		"no gain":       {mk("x", "confirmed", "missing"), false},
		"lost part":     {append(mk("x", "confirmed", "confirmed"), row{Query: "2", Profile: "x", Outcome: outcomeComplete, Parts: []partState{{State: "missing"}}}), false},
		"unknown part":  {append(mk("x", "confirmed", "confirmed"), row{Query: "2", Profile: "x", Outcome: outcomeComplete, Parts: []partState{{State: "unknown"}}}), false},
		"failure":       {failed, false},
		"false quote":   {falseQuote, false},
		"hidden source": {hidden, false},
		"no rows":       {nil, false},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			against := base
			if len(tc.candidate) > len(base) {
				against = append(
					slices.Clone(base),
					row{Query: "2", Outcome: outcomeComplete, Parts: []partState{{State: "missing"}}},
				)
			}
			// Act.
			got := decide(against, tc.candidate)
			// Assert.
			if got.Promote != tc.want || (len(got.Reasons) == 0) != tc.want {
				t.Fatalf("%+v", got)
			}
		})
	}
	if got := decide(base, []row{{Query: "1"}, {Query: "0"}}); got.Promote {
		t.Fatal("compared different questions")
	}
}

func TestShippedDatasetSplitsShareNoDocument(t *testing.T) {
	owners := map[string]string{}
	for _, split := range []string{"dev", "holdout"} {
		// Arrange.
		in, err := load("../datasets/context-v1", split)
		if err != nil {
			t.Fatal(err)
		}
		// Act.
		err = checkParts(testHost(t, in.Documents...).store, in.Queries)
		// Assert.
		if err != nil {
			t.Fatal(err)
		}
		for _, q := range in.Queries {
			kinds := []string{}
			for _, p := range q.Parts {
				kinds = append(kinds, p.Kind)
				if owner, used := owners[p.Document]; used && owner != split {
					t.Fatalf("%s: %s belongs to %s", q.ID, p.Document, owner)
				}
				owners[p.Document] = split
			}
			if !slices.Equal(kinds, []string{"rule", "caveat"}) {
				t.Fatalf("%s: %v", q.ID, kinds)
			}
		}
	}
	if _, err := load("../datasets/context-v1", "other"); err == nil {
		t.Fatal("unknown split accepted")
	}
}
