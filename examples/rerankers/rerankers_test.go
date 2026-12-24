package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

// service answers in the format of one provider. The scores are invented and are given to
// the texts in the order of the request.
type service struct {
	name    string
	path    string
	address string // what the path of the base address is
	list    string // the field of the request with the texts
	answer  string
	item    string

	scores []float64
	status int
	moved  string // the address of a redirect
	during func()
	calls  atomic.Int64
	sent   string
	texts  []string
}

func services() []*service {
	const cohereAnswer, cohereItem = `{"results":[%s]}`, `{"index":%d,"relevance_score":%v}`
	return []*service{
		{name: jinaV35, path: "/v1/rerank", address: "/v1", list: "documents",
			answer: `{"model":"jina-reranker-v3.5","usage":{"total_tokens":9},"results":[%s]}`, item: cohereItem},
		{name: cohereFast, path: "/v2/rerank", list: "documents", answer: cohereAnswer, item: cohereItem},
		{name: coherePro, path: "/v2/rerank", list: "documents", answer: cohereAnswer, item: cohereItem},
		{name: ownServer, path: "/rerank", list: "texts", answer: `[%s]`, item: `{"index":%d,"score":%v}`},
	}
}

func (s *service) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.calls.Add(1)
	body, _ := io.ReadAll(r.Body)
	s.sent = r.URL.Path + " " + r.Header.Get("Authorization") + " " + string(body)
	var request map[string]json.RawMessage
	_ = json.Unmarshal(body, &request)
	s.texts = nil
	_ = json.Unmarshal(request[s.list], &s.texts)
	if s.during != nil {
		s.during()
	}
	w.Header().Set("Content-Type", "application/json")
	if s.moved != "" {
		w.Header().Set("Location", s.moved)
	}
	if s.status != 0 {
		w.WriteHeader(s.status)
		_, _ = io.WriteString(w, `{"message":"private"}`)
		return
	}
	items := make([]string, 0, len(s.scores))
	for i, v := range slices.Backward(s.scores) { // Not in the order of the request.
		items = append(items, fmt.Sprintf(s.item, i, v))
	}
	_, _ = fmt.Fprintf(w, s.answer, strings.Join(items, ","))
}

func (s *service) start(t *testing.T, minimum float64) (settings, choice) {
	t.Helper()
	host := httptest.NewServer(s)
	t.Cleanup(host.Close)
	chosen := settings{reranker: s.name, address: host.URL + s.address, key: "key", minimum: minimum}
	c, err := choose(chosen)
	if err != nil {
		t.Fatal(err)
	}
	return chosen, c
}

// eachService runs one check with every reranker, so that all of them keep one contract.
func eachService(t *testing.T, check func(*testing.T, *service)) {
	t.Helper()
	for _, s := range services() {
		t.Run(s.name, func(t *testing.T) { check(t, s) })
	}
}

func hits() retrieval.ResultSet[noteMeta] {
	hit := func(id, text, team string, score float64) note {
		return note{ID: id, Content: text, Meta: noteMeta{Team: team},
			Score: score, ScoreState: retrieval.ScorePresent, ScoreSemantics: "first"}
	}
	return retrieval.NewResultSet([]note{
		hit("a", "same text", "one", 4), hit("b", "other text", "two", 3),
		hit("c", "same text", "three", 2), hit("d", "last text", "four", 1),
	}, retrieval.DocumentIDResolver[noteMeta]{})
}

func ids(rs retrieval.ResultSet[noteMeta]) string {
	var out []string
	for _, item := range rs.Documents() {
		out = append(out, item.ID)
	}
	return strings.Join(out, " ")
}

func unchanged(rs retrieval.ResultSet[noteMeta]) bool {
	return reflect.DeepEqual(rs.Documents(), hits().Documents())
}

func reader(t *testing.T, revoked *atomic.Bool) (filter.Schema, access.Binding) {
	t.Helper()
	schema, read, err := supportReader(func(context.Context, access.Snapshot) error {
		if revoked.Load() {
			return errors.New("revoked")
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	return schema, read
}

func TestDelivery(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange: a negative score, a zero and two equal scores.
		s.scores = []float64{0, -0.5, 0.75, 0}
		_, c := s.start(t, 0)

		// Act
		out, err := c.ranker.Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", hits())

		// Assert: documents with the same text keep their own metadata and first score.
		if err != nil || ids(out) != "c a d b" || s.calls.Load() != 1 || len(s.texts) != 4 {
			t.Fatalf("%q, %v, %d calls, sent %s", ids(out), err, s.calls.Load(), s.sent)
		}
		teams, scores, first := []string{
			"three",
			"one",
			"four",
			"two",
		}, []float64{
			0.75,
			0,
			0,
			-0.5,
		}, []float64{
			2,
			4,
			1,
			3,
		}
		for i, item := range out.Documents() {
			if item.Meta.Team != teams[i] || item.Score != scores[i] || item.ScoreState != retrieval.ScorePresent ||
				item.ScoreSemantics == "first" || len(item.ScoreHistory) != 1 || item.ScoreHistory[0].Value != first[i] {
				t.Errorf("place %d: %+v", i+1, item)
			}
		}
	})
}

func TestIncompleteAnswer(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange: the last document has no score.
		s.scores = []float64{0.1, 0.2, 0.3}
		_, c := s.start(t, 0)

		// Act
		out, err := c.ranker.Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", hits())

		// Assert
		if !errors.Is(err, ragy.ErrProtocol) || !unchanged(out) || s.calls.Load() != 1 {
			t.Fatalf("%+v, %v, %d calls", out.Documents(), err, s.calls.Load())
		}
	})
}

func TestTooManyRequests(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange
		s.status = http.StatusTooManyRequests
		_, c := s.start(t, 0)

		// Act
		out, err := c.ranker.Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", hits())
		shown, hostErr := c.rank(t.Context(), retrieval.UnrestrictedRead(), "question", hits())

		// Assert: one call each, no repetition. The host shows nothing and asks no other service.
		if !errors.Is(err, ragy.ErrUnavailable) || !unchanged(out) || strings.Contains(err.Error(), "private") {
			t.Fatalf("%+v, %v", out.Documents(), err)
		}
		if !errors.Is(hostErr, ragy.ErrUnavailable) || !shown.IsEmpty() || s.calls.Load() != 2 {
			t.Fatalf("%q, %v, %d calls", ids(shown), hostErr, s.calls.Load())
		}
	})
}

func TestRedirectIsNotFollowed(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange: following it would send the texts and the key to another address.
		other := &service{list: s.list}
		host := httptest.NewServer(other)
		defer host.Close()
		s.status, s.moved = http.StatusTemporaryRedirect, host.URL
		_, c := s.start(t, 0)

		// Act
		out, err := c.rank(t.Context(), retrieval.UnrestrictedRead(), "question", hits())

		// Assert
		if err == nil || !out.IsEmpty() || s.calls.Load() != 1 || other.calls.Load() != 0 {
			t.Fatalf("%q, %v, %d calls, %d to another address", ids(out), err, s.calls.Load(), other.calls.Load())
		}
	})
}

// hollow says that it has notes and gives none.
type hollow struct{ retrieval.ResultSet[noteMeta] }

func (hollow) Documents() []note { return nil }

func TestSetWithoutDocumentsIsNotSent(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange
		_, c := s.start(t, 0)

		// Act
		out, err := c.ranker.Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", hollow{hits()})

		// Assert
		if err != nil || !out.IsEmpty() || s.calls.Load() != 0 {
			t.Fatalf("%q, %v, %d calls", ids(out), err, s.calls.Load())
		}
	})
}

// modest says that it is empty and gives its notes once.
type modest struct {
	retrieval.ResultSet[noteMeta]

	read *int
}

func (modest) IsEmpty() bool { return true }
func (modest) Len() int      { return 0 }

func (m modest) Documents() []note {
	if *m.read++; *m.read > 1 {
		return nil
	}
	return m.ResultSet.Documents()
}

func TestDocumentsOfTheSetComeBackWithAnError(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange
		s.status = http.StatusServiceUnavailable
		_, c := s.start(t, 0)
		want := ids(hits())

		// Act
		out, err := c.ranker.Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", modest{hits(), new(int)})

		// Assert
		if !errors.Is(err, ragy.ErrUnavailable) || ids(out) != want || s.calls.Load() != 1 {
			t.Fatalf("%q, want %q, %v, %d calls", ids(out), want, err, s.calls.Load())
		}
	})
}

func TestForbiddenNoteIsNotSent(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange
		s.scores = []float64{0.3, 0.2, 0.1}
		_, c := s.start(t, 0)
		var revoked atomic.Bool
		schema, read := reader(t, &revoked)
		index, err := openNotes(schema)
		if err != nil {
			t.Fatal(err)
		}

		// Act
		found, err := find(t.Context(), index, read)
		if err != nil {
			t.Fatal(err)
		}
		_, err = c.rank(t.Context(), read, question, found)

		// Assert
		if err != nil || len(s.texts) != 3 || strings.Contains(s.sent, "payroll") {
			t.Fatalf("%v, sent %s", err, s.sent)
		}
	})
}

func TestRevokedReader(t *testing.T) {
	for name, calls := range map[string]int64{"before": 0, "during": 1} {
		t.Run(name, func(t *testing.T) {
			eachService(t, func(t *testing.T, s *service) {
				// Arrange
				var revoked atomic.Bool
				_, read := reader(t, &revoked)
				revoked.Store(calls == 0)
				s.scores, s.during = []float64{4, 3, 2, 1}, func() { revoked.Store(true) }
				_, c := s.start(t, 0)

				// Act
				out, err := c.ranker.Rerank(t.Context(), read, "question", hits())

				// Assert
				if !access.IsProtectionFailure(err) || !out.IsEmpty() || s.calls.Load() != calls {
					t.Fatalf("%q, %v, %d calls", ids(out), err, s.calls.Load())
				}
			})
		})
	}
}

func TestCancellation(t *testing.T) {
	for name, calls := range map[string]int64{"before": 0, "during": 1} {
		t.Run(name, func(t *testing.T) {
			eachService(t, func(t *testing.T, s *service) {
				// Arrange
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				if calls == 0 {
					cancel()
				}
				s.scores, s.during = []float64{4, 3, 2, 1}, cancel
				_, c := s.start(t, 0)

				// Act
				out, err := c.ranker.Rerank(ctx, retrieval.UnrestrictedRead(), "question", hits())

				// Assert
				if !errors.Is(err, context.Canceled) || !out.IsEmpty() || s.calls.Load() != calls {
					t.Fatalf("%q, %v, %d calls", ids(out), err, s.calls.Load())
				}
			})
		})
	}
}

func TestAnotherRerankerKeepsTheIndex(t *testing.T) {
	// Arrange: one index and one search. The scales of the invented scores differ.
	schema, read := reader(t, new(atomic.Bool))
	index, err := openNotes(schema)
	if err != nil {
		t.Fatal(err)
	}
	found, err := find(t.Context(), index, read)
	if err != nil {
		t.Fatal(err)
	}
	before := found.Documents()
	semantics := map[string]retrieval.ScoreSemantics{}
	for _, s := range services() {
		minimum := 0.5
		s.scores = []float64{0.9, 0.6, 0.1}
		if s.name == ownServer {
			minimum, s.scores = -2, []float64{4, -1, -7}
		}
		_, c := s.start(t, minimum)

		// Act
		out, err := c.rank(t.Context(), read, question, found)

		// Assert: the same candidates go to every reranker, and its own threshold leaves two.
		if err != nil || out.Len() != 2 || !reflect.DeepEqual(found.Documents(), before) ||
			s.texts[0] != before[0].Content || len(s.texts) != len(before) {
			t.Fatalf("%s: %q, %v, sent %q", s.name, ids(out), err, s.texts)
		}
		semantics[s.name] = out.Documents()[0].ScoreSemantics
	}
	if semantics[jinaV35] == semantics[coherePro] || semantics[jinaV35] == semantics[ownServer] {
		t.Fatalf("two providers share one scale: %v", semantics)
	}
}

func TestThresholdIsInclusive(t *testing.T) {
	// Arrange
	s := services()[0]
	s.scores = []float64{0.4, 0.5, 0.6, 0}
	_, c := s.start(t, 0.5)

	// Act
	out, err := c.rank(t.Context(), retrieval.UnrestrictedRead(), "question", hits())

	// Assert
	if err != nil || ids(out) != "c b" {
		t.Fatalf("%q, %v", ids(out), err)
	}
}

func TestChoiceIsExplicit(t *testing.T) {
	// Arrange: a local address, so that no mistake here can reach a real service.
	s := &service{}
	host := httptest.NewServer(s)
	defer host.Close()
	for name, c := range map[string]struct {
		settings settings
		want     error
	}{
		"nothing":       {settings{address: host.URL}, errChoice},
		"no threshold":  {settings{reranker: jinaV35, address: host.URL, key: "key", minimum: math.NaN()}, errChoice},
		"unknown model": {settings{reranker: "jina-reranker-v3", address: host.URL, key: "key"}, errChoice},
		"tei address":   {settings{reranker: ownServer}, ragy.ErrInvalidArgument},
		"jina key":      {settings{reranker: jinaV35, address: host.URL}, ragy.ErrInvalidArgument},
		"cohere key":    {settings{reranker: cohereFast, address: host.URL}, errKey},
	} {
		t.Run(name, func(t *testing.T) {
			var out strings.Builder

			// Act
			err := run(t.Context(), c.settings, &out)

			// Assert
			if !errors.Is(err, c.want) || out.Len() != 0 || s.calls.Load() != 0 {
				t.Fatalf("%q, %v, %d calls", out.String(), err, s.calls.Load())
			}
		})
	}
}

func TestRun(t *testing.T) {
	eachService(t, func(t *testing.T, s *service) {
		// Arrange
		s.scores = []float64{0.25, 0.75, 0.5}
		chosen, _ := s.start(t, 0.5)
		var out strings.Builder

		// Act
		err := run(t.Context(), chosen, &out)

		// Assert
		if s.name != ownServer && !strings.Contains(s.sent, `"model":"`+s.name+`"`) {
			t.Fatalf("another model: %s", s.sent)
		}
		if s.name == ownServer && !strings.Contains(s.sent, `"raw_scores":true`) {
			t.Fatalf("not a raw score: %s", s.sent)
		}
		lines := strings.Split(strings.TrimSpace(out.String()), "\n")
		if err != nil || len(lines) != 2 || !strings.HasPrefix(lines[0], "1 ") ||
			!strings.HasSuffix(lines[0], " 0.75") ||
			!strings.HasPrefix(lines[1], "2 ") ||
			!strings.HasSuffix(lines[1], " 0.50") {
			t.Fatalf("%q, %v", out.String(), err)
		}
	})
}
