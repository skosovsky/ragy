//go:build darwin || linux

package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// fixture is a host with four documents in the old pair and an empty new pair.
type fixture struct {
	folder   string
	service  *service
	host     *host
	old, new *pair
}

func open(t *testing.T) *fixture {
	t.Helper()
	s := newService()
	address, stop, err := s.start(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(stop)
	sdk, err := localSDK(t.Context(), address)
	if err != nil {
		t.Fatal(err)
	}
	folder := t.TempDir()
	f := &fixture{service: s, folder: folder}
	if f.old, err = openPair(folder+"/old", sdk, oldModel); err != nil {
		t.Fatal(err)
	}
	if f.new, err = openPair(folder+"/new", sdk, newModel); err != nil {
		t.Fatal(err)
	}
	f.host = openHost(f.old)
	if err = f.host.change(t.Context(), handbook()...); err != nil {
		t.Fatal(err)
	}
	return f
}

func (f *fixture) must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestRequestsOfBothModels(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	f.must(t, f.host.build(t.Context(), f.new))

	// Act
	_, errOld := f.host.check(t.Context(), f.old, questions()[:1])
	_, errNew := f.host.check(t.Context(), f.new, questions()[:1])

	// Assert
	if errOld != nil || errNew != nil {
		t.Fatal(errOld, errNew)
	}
	texts := map[string][]string{}
	for _, r := range f.service.recorded() {
		for _, item := range r.Requests {
			if item.Model != "models/"+r.model || item.Dimension != dimension || len(item.Content.Parts) != 1 {
				t.Fatalf("request %+v", item)
			}
			name := r.model + " " + item.TaskType
			texts[name] = append(texts[name], item.Content.Parts[0].Text)
		}
	}
	var plain, prefixed []string
	for _, d := range handbook() {
		plain, prefixed = append(plain, d.Text), append(prefixed, "title: none | text: "+d.Text)
	}
	question := questions()[0].Text
	for name, want := range map[string][]string{
		oldModel + " RETRIEVAL_DOCUMENT": plain,
		oldModel + " RETRIEVAL_QUERY":    {question},
		newModel + " ":                   append(prefixed, "task: search result | query: "+question),
	} {
		if !slices.Equal(texts[name], want) {
			t.Errorf("%s: %q, want %q", name, texts[name], want)
		}
		delete(texts, name)
	}
	if len(texts) != 0 {
		t.Errorf("other requests: %q", texts)
	}
}

func TestPreparedTextIsRefused(t *testing.T) {
	t.Parallel()
	for _, text := range []string{
		"title: none | text: Vacation", "title: Rules | text: Vacation", "task: search result | query: vacation",
		"title: Rules | HR | text: Vacation", "task: a | b | query: vacation", "\ufeff\u00a0title: none | text: Vacation",
		"\vtitle: none | text: Vacation", "\u0085task: search result | query: vacation",
		"title : none |\u00a0text: Vacation",
		"title: none |\vtext: Vacation", "title\u0085: none |\u0085text\v: Vacation",
		"task\v: search result |\ufeffquery : vacation",
		" \n TITLE:none|TEXT:Vacation", "task: sentence similarity | query: vacation",
	} {
		// Arrange
		f := open(t)
		before, position := len(f.service.recorded()), f.old.applied()

		// Act
		changed := f.host.change(t.Context(), document{Key: "x", Title: "X", Text: text, Group: staff})
		_, asked := f.host.check(t.Context(), f.old, []question{{Text: text, Group: staff, Key: "vacation"}})

		// Assert
		if !errors.Is(changed, errPrepared) || !errors.Is(asked, errPrepared) ||
			len(f.service.recorded()) != before || f.old.applied() != position || len(f.host.log) != position {
			t.Fatalf("%q: %v, %v", text, changed, asked)
		}
	}
}

// A space of any kind may stand at any of the six places of an instruction.
func TestSpacesDoNotHideAnInstruction(t *testing.T) {
	t.Parallel()
	// Arrange
	spaces := []string{"", "\ufeff", "\r\n", " \n\t "}
	for r := range rune(0x3001) {
		if unicode.IsSpace(r) {
			spaces = append(spaces, string(r))
		}
	}
	for _, parts := range [][]string{{"title", ":", "none", "|", "text", ": V"}, {"Task", ":", "search", "|", "QUERY", ": V"}} {
		for place := range parts {
			for _, space := range spaces {
				text := strings.Join(parts[:place], "") + space + strings.Join(parts[place:], "")

				// Act and assert
				if !prepared(text) {
					t.Errorf("%q is accepted", text)
				}
			}
		}
	}
}

func TestOrdinaryTextIsNotPrepared(t *testing.T) {
	t.Parallel()
	// Arrange
	for _, text := range []string{"The task: write a query.", "title: a book about text", "query: vacation"} {
		// Act and assert
		if prepared(text) {
			t.Errorf("%q is refused", text)
		}
	}
}

func TestSpaces(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	for _, p := range []*pair{f.old, f.new} {
		// Act
		s := p.encoder.Space()
		// Assert
		if s.Dimension != 768 || s.Metric != embedding.Cosine || s.ModelRevision != "unobserved" ||
			s.VectorSpace != s.Model+"/retrieval" {
			t.Errorf("%+v", s)
		}
	}
}

func TestAnswerOfAnotherWidth(t *testing.T) {
	t.Parallel()
	for _, width := range []int{dimension - 1, 3072} {
		// Arrange
		f := open(t)
		f.service.set(func(s *service) { s.width = width })

		// Act
		err := f.host.build(t.Context(), f.new)

		// Assert
		if !errors.Is(err, ragy.ErrProtocol) || f.new.applied() != 0 || f.new.encoder.spent().KnownTokens == 0 {
			t.Fatalf("%d: %v", width, err)
		}
	}
}

// The old model gives vectors of any length. A long vector must not win because of it.
func TestLengthOfTheVectorDoesNotDecide(t *testing.T) {
	t.Parallel()
	// Arrange: the long text has the word of the question twice, so Dot would put it first.
	f := open(t)
	long := "vacation vacation"
	var longSb180 strings.Builder
	for i := range 100 {
		longSb180.WriteString(" w" + strconv.Itoa(i))
	}
	long += longSb180.String()
	f.must(t, f.host.change(t.Context(), document{Key: "long", Title: "Long", Text: long, Group: staff}))
	f.must(t, f.host.build(t.Context(), f.new))
	for p, unit := range map[*pair]bool{f.old: false, f.new: true} {
		texts := []string{"vacation tickets desk head team"}

		// Act
		vectors, err := p.encoder.encode(t.Context(), embedding.Document, texts)

		// Assert
		if err != nil {
			t.Fatal(err)
		}
		for _, v := range vectors {
			var square float64
			for _, x := range v.Vector {
				square += float64(x) * float64(x)
			}
			if (square > 0.999 && square < 1.001) != unit {
				t.Fatalf("%s: squared length %v", p.name, square)
			}
		}
		if _, err = f.host.check(t.Context(), p, questions()); err != nil {
			t.Fatalf("%s: %v", p.name, err)
		}
	}
}

func TestIndexRefusesTheOtherModel(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	f.must(t, f.host.build(t.Context(), f.new))
	for asked, read := range map[*pair]*pair{f.old: f.new, f.new: f.old} {
		foreign, err := asked.encoder.encode(t.Context(), embedding.Query, []string{"vacation"})
		if err != nil {
			t.Fatal(err)
		}
		reading, err := f.host.openOn(t.Context(), read, staff)
		if err != nil {
			t.Fatal(err)
		}

		// Act
		found, err := read.nearest(t.Context(), reading.read, foreign[0], 3)

		// Assert: both vectors have 768 numbers, so only the space tells them apart.
		if err == nil || found.Len() != 0 || len(foreign[0].Vector) != dimension {
			t.Fatalf("%s reads a question of %s: %v", read.name, asked.name, err)
		}
	}
}

func TestNewIndexEncodesEverythingAgain(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	f.must(t, f.host.change(t.Context(), document{Key: "sick", Deleted: true}))
	before := f.old.encoder.spent()

	// Act
	f.must(t, f.host.build(t.Context(), f.new))

	// Assert: a removed document is not encoded and the old pair is not used.
	live := len(handbook()) - 1
	if got := f.new.encoder.spent(); got.Documents != live || got.Questions != 0 || f.old.encoder.spent() != before {
		t.Fatalf("new %+v, old %+v", got, f.old.encoder.spent())
	}
	if f.new.ledger == f.old.ledger || f.new.index == f.old.index || f.host.selected() != f.old {
		t.Fatal("the pairs share something")
	}
	f.must(t, f.new.verify(t.Context(), f.host.present()))
}

func TestChangesBeforeTheSwitch(t *testing.T) {
	t.Parallel()
	// Arrange: the new index exists before the source changes.
	f := open(t)
	f.must(t, f.host.build(t.Context(), f.new))
	stale, err := f.host.open(t.Context(), staff)
	if err != nil {
		t.Fatal(err)
	}
	encoded := f.new.encoder.spent().Documents

	// Act
	for _, d := range changes() {
		f.must(t, f.host.change(t.Context(), d))
	}
	unchanged := f.new.encoder.spent().Documents == encoded
	answers, err := f.host.move(t.Context(), f.new, questions())

	// Assert
	if err != nil || !unchanged || f.host.selected() != f.new || len(answers) != len(questions()) {
		t.Fatalf("%v, %v, %+v", err, unchanged, answers)
	}
	if found, readErr := stale.ask(t.Context(), "sick note"); !errors.Is(readErr, errBehind) || found.Len() != 0 {
		t.Fatalf("an old read gives %d documents, %v", found.Len(), readErr)
	}
	for group, want := range map[string][]string{staff: {"parking", "vacation"}, managers: {"travel"}} {
		if got := keysOf(t, f.host, group); !slices.Equal(got, want) {
			t.Errorf("%s sees %q, want %q", group, got, want)
		}
	}
}

func keysOf(t *testing.T, h *host, group string) []string {
	t.Helper()
	reading, err := h.open(t.Context(), group)
	if err != nil {
		t.Fatal(err)
	}
	found, err := reading.ask(t.Context(), "vacation sick note travel tickets parking")
	if err != nil {
		t.Fatal(err)
	}
	var keys []string
	for _, d := range found.Documents() {
		keys = append(keys, keyOf(d))
	}
	slices.Sort(keys)
	return keys
}

func TestUnfinishedIndexIsNotSelected(t *testing.T) {
	t.Parallel()
	// Arrange: the service stops after the first of two batches.
	f := open(t)
	f.service.set(func(s *service) { s.stopAfter = len(s.requests) + 1 })

	// Act
	_, err := f.host.move(t.Context(), f.new, questions())

	// Assert
	published := f.new.encoder.spent().Documents
	if !errors.Is(err, ragy.ErrUnavailable) || f.host.selected() != f.old || f.new.applied() != 0 ||
		published != batchSize {
		t.Fatalf("%v, %d of %d documents", err, published, len(handbook()))
	}
	f.service.set(func(s *service) { s.stopAfter = 0 })
	if got := keysOf(t, f.host, staff); len(got) != 4 {
		t.Fatalf("the old pair gives %q", got)
	}

	// Act: the repeat encodes only what is not published yet.
	_, err = f.host.move(t.Context(), f.new, questions())

	// Assert
	if err != nil || f.host.selected() != f.new || f.new.encoder.spent().Documents != len(handbook()) {
		t.Fatalf("%v, %+v", err, f.new.encoder.spent())
	}
}

// An interrupted build may stop at any step of a publication. The next one finishes it.
func TestInterruptedBuildIsRepeated(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	interrupted := 0
	for wait := time.Millisecond; wait < 200*time.Millisecond && f.new.applied() == 0; wait += 2 * time.Millisecond {
		ctx, cancel := context.WithTimeout(t.Context(), wait)
		if f.host.build(ctx, f.new) != nil {
			interrupted++
		}
		cancel()
	}

	// Act
	_, err := f.host.move(t.Context(), f.new, questions())

	// Assert
	if err != nil || interrupted == 0 || f.host.selected() != f.new {
		t.Fatalf("%d interruptions, %v", interrupted, err)
	}
}

// A service may give another vector for the same text, so a paid vector is kept until it is published.
func TestFailedPublicationKeepsTheVectors(t *testing.T) {
	t.Parallel()
	// Arrange: the index cannot be written.
	f := open(t)
	index, err := filepath.Glob(filepath.Join(f.folder, "new", "index", "*"))
	if err != nil || len(index) != 1 {
		t.Fatal(index, err)
	}
	// A regular file blocks directory traversal even for a container running as root.
	saved := index[0] + ".saved"
	f.must(t, os.Rename(index[0], saved))
	f.must(t, os.WriteFile(index[0], nil, 0o600))
	failed := f.host.build(t.Context(), f.new)
	spent := f.new.encoder.spent().Documents
	f.must(t, os.Remove(index[0]))
	f.must(t, os.Rename(saved, index[0]))

	// Act
	_, err = f.host.move(t.Context(), f.new, questions())

	// Assert
	if failed == nil || err != nil || spent != batchSize || f.new.encoder.spent().Documents != len(handbook()) {
		t.Fatalf("%v, %v, %d then %+v", failed, err, spent, f.new.encoder.spent())
	}
}

func TestGroupThatLostEverything(t *testing.T) {
	t.Parallel()
	// Arrange: the new pair misses the removal of the only document of the managers.
	f := open(t)
	f.must(
		t,
		f.host.change(t.Context(), document{Key: "salary", Title: "Salary", Text: "Paid monthly.", Group: managers}),
	)
	f.must(t, f.host.build(t.Context(), f.new))
	f.must(t, f.host.change(t.Context(), document{Key: "salary", Deleted: true}))

	// Act
	stale := f.new.verify(t.Context(), f.host.present())
	_, err := f.host.move(t.Context(), f.new, questions())

	// Assert
	if !errors.Is(stale, errIndex) || err != nil {
		t.Fatal(stale, err)
	}
}

func TestLostPublicationIsNotSelected(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	f.must(t, f.host.build(t.Context(), f.new))
	f.must(t, f.new.withdraw(t.Context(), "travel", 99))

	// Act
	_, err := f.host.move(t.Context(), f.new, questions()[:1])

	// Assert
	if !errors.Is(err, errIndex) || f.host.selected() != f.old {
		t.Fatal(err)
	}
}

func TestWrongAnswerIsNotSelected(t *testing.T) {
	t.Parallel()
	first := questions()[0]
	for name, change := range map[string]func(*question){
		"another document": func(q *question) { q.Key = "travel" },
		"later document":   func(q *question) { q.Key, q.Quote = "parking", "given by the office manager" },
		"another title":    func(q *question) { q.Title = "Holidays" },
		"another quote":    func(q *question) { q.Quote = "approved by nobody" },
		"quote elsewhere":  func(q *question) { q.Quote = "given by the office manager" },
		"another group":    func(q *question) { q.Group = managers },
		"visible document": func(q *question) { q.Hidden = "vacation" },
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			// Arrange
			f := open(t)
			q := first
			change(&q)

			// Act
			_, err := f.host.move(t.Context(), f.new, []question{q})

			// Assert
			if !errors.Is(err, errAnswer) || f.host.selected() != f.old {
				t.Fatal(err)
			}
		})
	}
}

func TestUselessQuestion(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)

	// Act
	_, err := f.host.move(t.Context(), f.new, []question{{Text: "vacation", Group: staff}})

	// Assert
	if !errors.Is(err, ragy.ErrInvalidArgument) || f.host.selected() != f.old {
		t.Fatal(err)
	}
}

func TestHiddenDocumentMustBeKnown(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)

	// Act
	_, err := f.host.move(t.Context(), f.new, []question{{Text: "vacation", Group: staff, Hidden: "typo"}})

	// Assert
	if !errors.Is(err, ragy.ErrInvalidArgument) || f.host.selected() != f.old {
		t.Fatal(err)
	}
}

// A change that arrives during the switch belongs to the new pair.
func TestChangeDuringTheSwitch(t *testing.T) {
	t.Parallel()
	// Arrange: the removal starts while the new model is encoding.
	f := open(t)
	removed := make(chan error, 1)
	var once sync.Once
	f.service.set(func(s *service) {
		s.arrived = func(model string) {
			if model != newModel {
				return
			}
			once.Do(func() {
				go func() { removed <- f.host.change(t.Context(), document{Key: sick, Deleted: true}) }()
				time.Sleep(200 * time.Millisecond)
			})
		}
	})

	// Act
	_, err := f.host.move(t.Context(), f.new, questions())

	// Assert
	if changed := <-removed; err != nil || changed != nil || f.new.applied() != len(f.host.present()) {
		t.Fatalf("%v, %v, applied %d", err, changed, f.new.applied())
	}
	if got := keysOf(t, f.host, staff); !slices.Equal(got, []string{parking, travel, vacation}) {
		t.Fatalf("%q", got)
	}
}

func TestLongestTextIsQuoted(t *testing.T) {
	t.Parallel()
	// Arrange: JSON writes every sign of this text in six bytes.
	f := open(t)
	text := "longest " + strings.Repeat("&", maxText-len("longest "))
	f.must(t, f.host.change(t.Context(), document{Key: "long", Title: "Long", Text: text, Group: staff}))

	// Act
	_, err := f.host.check(t.Context(), f.old, []question{
		{Text: "longest", Group: staff, Key: "long", Title: "Long", Quote: text},
	})

	// Assert
	if err != nil {
		t.Fatal(err)
	}
}

func TestUnusableFieldsAreRefused(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	good := document{Key: "x", Title: "X", Text: "x", Group: staff}
	for _, bad := range []string{"", "\xff", strings.Repeat("a", maxName+1)} {
		for name, set := range map[string]func(*document){
			"key": func(d *document) { d.Key = bad }, "title": func(d *document) { d.Title = bad },
			"group":       func(d *document) { d.Group = bad },
			"removed key": func(d *document) { d.Key, d.Deleted = bad, true },
		} {
			d := good
			set(&d)

			// Act
			err := f.host.change(t.Context(), d)

			// Assert
			if !errors.Is(err, ragy.ErrInvalidArgument) || len(f.host.present()) != len(handbook()) {
				t.Fatalf("%s %.5q: %v", name, bad, err)
			}
		}
	}
}

// Only the key of a removal counts. A group that no index accepts would stop every later switch.
func TestRemovalKeepsOnlyTheKey(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)

	// Act
	removed := f.host.change(
		t.Context(),
		document{Key: sick, Deleted: true, Title: "\xff", Text: "\xff", Group: "\xff"},
	)
	_, err := f.host.move(t.Context(), f.new, questions())

	// Assert
	log := f.host.present()
	if removed != nil || err != nil || log[len(log)-1] != (document{Key: sick, Deleted: true}) {
		t.Fatalf("%v, %v, %+v", removed, err, log[len(log)-1])
	}
}

func TestTooManyDocuments(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	many := make([]document, 0, maxRecords)
	for i := range maxRecords - len(handbook()) + 1 {
		many = append(many, document{Key: strconv.Itoa(i), Title: "X", Text: "x", Group: managers})
	}
	calls := len(f.service.recorded())

	// Act
	err := f.host.change(t.Context(), many...)

	// Assert
	if !errors.Is(err, ragy.ErrInvalidArgument) || len(f.host.present()) != len(handbook()) ||
		len(f.service.recorded()) != calls {
		t.Fatal(err)
	}
	if err = f.host.change(t.Context(), append(many[1:], document{Key: "0", Deleted: true})...); err != nil {
		t.Fatal(err)
	}
	if got := keysOf(t, f.host, staff); len(got) != len(handbook()) {
		t.Fatalf("%q", got)
	}
}

// An edit does not end a read. It keeps the earlier text and its original.
func TestEarlierReadQuotesItsOwnRevision(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	reading, err := f.host.open(t.Context(), staff)
	if err != nil {
		t.Fatal(err)
	}
	edited := document{Key: vacation, Title: "Vacation", Text: "Vacation is approved by the director.", Group: staff}
	f.must(t, f.host.change(t.Context(), edited))
	q := questions()[0]

	// Act
	found, err := reading.ask(t.Context(), q.Text)
	if err != nil {
		t.Fatal(err)
	}
	_, earlier := reading.answer(t.Context(), q, found)
	_, later := f.host.check(t.Context(), f.old, []question{q})

	// Assert
	if earlier != nil || !errors.Is(later, errAnswer) {
		t.Fatalf("%v, %v", earlier, later)
	}
}

func TestLateBuildKeepsThePosition(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	log := f.host.present()

	// Act
	err := f.old.catchUp(t.Context(), log[:1])

	// Assert
	if err != nil || f.old.applied() != len(log) {
		t.Fatalf("%v, %d", err, f.old.applied())
	}
}

func TestActivePairIsNotSelectedAgain(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	_, err := f.host.move(t.Context(), f.new, questions())
	f.must(t, err)

	// Act
	_, again := f.host.move(t.Context(), f.new, questions())
	_, back := f.host.rollback(t.Context(), questions())

	// Assert
	if !errors.Is(again, ragy.ErrInvalidArgument) || back != nil || f.host.selected() != f.old {
		t.Fatalf("%v, %v", again, back)
	}
}

func TestQuoteIsComparedWithTheOriginal(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	reading, err := f.host.open(t.Context(), staff)
	if err != nil {
		t.Fatal(err)
	}
	q := questions()[0]
	found, err := reading.ask(t.Context(), q.Text)
	if err != nil {
		t.Fatal(err)
	}
	first := found.Documents()[0]
	report, err := reading.message(t.Context(), found, map[string][]retrieval.DeliveryPart{q.Key: {{
		OriginalIndex: 0, Span: source.ByteSpan{Start: 0, End: len(first.Content)},
		Location: first.SourceMapping.Fragments()[0].Location,
	}}})
	if err != nil {
		t.Fatal(err)
	}
	quote, _ := quoteIn(report.Delivered, q.Key, q.Quote)
	invented := quote
	invented.Text = strings.Repeat("x", len(quote.Text))

	// Act
	exact := reading.verify(t.Context(), report.Delivered, quote)
	wrong := reading.verify(t.Context(), report.Delivered, invented)
	f.host.mu.Lock()
	f.host.log[0].Text += " Changed."
	f.host.mu.Unlock()
	_, changed := reading.answer(t.Context(), q, found)

	// Assert
	if exact != nil || !errors.Is(wrong, errAnswer) || changed == nil {
		t.Fatalf("%v, %v, %v", exact, wrong, changed)
	}
}

func TestSwitchNeedsQuestions(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	// Act
	_, err := f.host.move(t.Context(), f.new, nil)
	// Assert
	if !errors.Is(err, ragy.ErrInvalidArgument) || f.host.selected() != f.old {
		t.Fatal(err)
	}
}

// readOnce fails when a question of one pair reaches the index of the other.
func readOnce(t *testing.T, h *host) {
	t.Helper()
	reading, err := h.open(t.Context(), staff)
	if err != nil {
		t.Error(err)
		return
	}
	found, err := reading.ask(t.Context(), "who approves vacation")
	if err != nil || found.Len() == 0 || keyOf(found.Documents()[0]) != vacation {
		t.Errorf("%d documents, %v", found.Len(), err)
	}
}

func TestReadsDuringTheSwitch(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	var stop atomic.Bool
	var group sync.WaitGroup
	for range 4 {
		group.Go(func() {
			for !stop.Load() && !t.Failed() {
				readOnce(t, f.host)
			}
		})
	}

	// Act
	var err error
	for range 3 {
		if _, err = f.host.move(t.Context(), f.new, questions()); err != nil {
			break
		}
		if _, err = f.host.rollback(t.Context(), questions()); err != nil {
			break
		}
	}
	stop.Store(true)
	group.Wait()

	// Assert
	if err != nil || f.host.selected() != f.old {
		t.Fatal(err)
	}
}

func TestRollbackKeepsRemovalsAndRights(t *testing.T) {
	t.Parallel()
	// Arrange: everything changes after the switch.
	f := open(t)
	if _, err := f.host.move(t.Context(), f.new, questions()); err != nil {
		t.Fatal(err)
	}
	for _, d := range changes() {
		f.must(t, f.host.change(t.Context(), d))
	}
	if f.old.applied() == f.new.applied() {
		t.Fatal("the old pair must be behind")
	}

	// Act
	_, err := f.host.rollback(t.Context(), questions())

	// Assert
	if err != nil || f.host.selected() != f.old {
		t.Fatal(err)
	}
	for group, want := range map[string][]string{staff: {"parking", "vacation"}, managers: {"travel"}} {
		if got := keysOf(t, f.host, group); !slices.Equal(got, want) {
			t.Errorf("%s sees %q, want %q", group, got, want)
		}
	}
}

func TestFailedRollbackKeepsTheNewPair(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	if _, err := f.host.rollback(t.Context(), questions()); !errors.Is(err, ragy.ErrInvalidArgument) {
		t.Fatalf("a rollback before a switch: %v", err)
	}
	if _, err := f.host.move(t.Context(), f.new, questions()); err != nil {
		t.Fatal(err)
	}
	f.must(t, f.host.change(t.Context(), changes()[0]))
	f.service.set(func(s *service) { s.refused = oldModel })

	// Act
	_, err := f.host.rollback(t.Context(), questions())

	// Assert
	if !errors.Is(err, ragy.ErrUnavailable) || f.host.selected() != f.new || len(keysOf(t, f.host, staff)) != 4 {
		t.Fatal(err)
	}
}

// A removal that the active pair could not apply stops its reads.
func TestUnappliedRemovalStopsReads(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	f.service.set(func(s *service) { s.refused = oldModel })
	edited := f.host.change(t.Context(), changes()[0])
	if _, err := f.host.open(t.Context(), staff); !errors.Is(edited, errBehind) || err != nil {
		t.Fatalf("an edit: %v, read %v", edited, err)
	}

	// Act
	removed := f.host.change(t.Context(), document{Key: "sick", Deleted: true})
	_, err := f.host.open(t.Context(), staff)

	// Assert
	if !errors.Is(removed, errBehind) || !errors.Is(err, errBehind) {
		t.Fatalf("%v, %v", removed, err)
	}
	f.service.set(func(s *service) { s.refused = "" })
	f.must(t, f.host.change(t.Context()))
	if got := keysOf(t, f.host, staff); !slices.Equal(got, []string{"parking", "travel", "vacation"}) {
		t.Fatalf("%q", got)
	}
}

// The same holds for a lost right: the new vector is refused, so the old copy must not be read.
func TestUnappliedMoveStopsReads(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	f.service.set(func(s *service) { s.refused = oldModel })

	// Act
	moved := f.host.change(t.Context(), document{Key: travel, Title: "Travel", Text: "Tickets.", Group: managers})
	_, err := f.host.open(t.Context(), staff)

	// Assert
	if !errors.Is(moved, errBehind) || !errors.Is(err, errBehind) {
		t.Fatalf("%v, %v", moved, err)
	}
}

// A refusal before the request is not a call.
func TestRefusalBeforeTheRequestIsNotACall(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	before, requests := f.old.encoder.spent(), len(f.service.recorded())
	invalid := string([]byte{0xff, 0xfe})

	// Act
	_, encoded := f.old.encoder.encode(t.Context(), embedding.Query, []string{invalid})
	recorded := map[string]error{}
	for _, text := range []string{invalid, " \n", strings.Repeat("a", maxText+1)} {
		recorded[text] = f.host.change(t.Context(), document{Key: "x", Title: "X", Text: text, Group: staff})
	}

	// Assert
	if !errors.Is(encoded, ragy.ErrInvalidArgument) || f.old.encoder.spent() != before ||
		len(f.service.recorded()) != requests {
		t.Fatalf("%v, %+v then %+v", encoded, before, f.old.encoder.spent())
	}
	for text, err := range recorded {
		if !errors.Is(err, ragy.ErrInvalidArgument) || len(f.host.present()) != len(handbook()) {
			t.Fatalf("%.10q: %v", text, err)
		}
	}
}

func TestSpending(t *testing.T) {
	t.Parallel()
	// Arrange
	f := open(t)
	f.service.set(func(s *service) { s.silent = true })
	f.must(t, f.host.change(t.Context(), changes()[0]))
	f.service.set(func(s *service) { s.silent = false })

	// Act
	_, err := f.host.check(t.Context(), f.old, questions()[:1])

	// Assert: four documents in two calls, one call without usage and one question.
	words := len(strings.Fields(questions()[0].Text))
	for _, d := range handbook() {
		words += len(strings.Fields(d.Text))
	}
	want := spending{Calls: 4, Documents: 5, Questions: 1, KnownTokens: int64(words), UnknownCalls: 1}
	if got := f.old.encoder.spent(); err != nil || got != want {
		t.Fatalf("%+v, want %+v, %v", got, want, err)
	}
}

func TestRun(t *testing.T) {
	t.Parallel()
	// Arrange
	var out strings.Builder
	// Act
	err := run(t.Context(), t.TempDir(), &out)
	// Assert
	if err != nil {
		t.Fatal(err)
	}
	for _, line := range []string{
		"built    gemini-embedding-2", "switched gemini-embedding-2", "returned gemini-embedding-001",
		"quality, price and live providers: NOT_RUN",
	} {
		if !strings.Contains(out.String(), line) {
			t.Errorf("no %q in\n%s", line, out.String())
		}
	}
}
