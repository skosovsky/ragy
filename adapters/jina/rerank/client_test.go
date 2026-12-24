package rerank_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/adapters/jina/rerank"
	"github.com/skosovsky/ragy/contracttest"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

// Protocol checked 2026-12-24 against https://api.jina.ai/openapi.json, RerankerV3Request and
// RerankingResponse. These fixtures do not attest the live service.
const (
	model   = "jina-reranker-v3.5"
	head    = `{"model":"jina-reranker-v3.5","object":"list","usage":{"total_tokens":17},"results":`
	results = `[{"index":2,"relevance_score":0.9},{"index":0,"relevance_score":0.5},{"index":1,"relevance_score":0.1}]`
	three   = head + results + `}`
)

func answer(results string) string { return head + results + `}` }

func counted() embedding.Usage { return embedding.Usage{InputTokens: 17, InputTokensKnown: true} }

type meta struct{ Page int }

// server answers every call with one status and body and keeps the last request.
type server struct {
	status int
	header http.Header
	body   string
	delay  time.Duration
	during func()
	calls  atomic.Int64
	path   string
	sent   http.Header
	last   string
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.calls.Add(1)
	body, _ := io.ReadAll(r.Body)
	s.path, s.sent, s.last = r.Method+" "+r.URL.String(), r.Header.Clone(), string(body)
	if s.during != nil {
		s.during()
	}
	select {
	case <-time.After(s.delay):
	case <-r.Context().Done():
		return
	}
	w.Header().Set("Content-Type", "application/json")
	maps.Copy(w.Header(), s.header)
	if s.status != 0 {
		w.WriteHeader(s.status)
	}
	_, _ = io.WriteString(w, s.body)
}

func start(t *testing.T, s http.Handler, change func(*rerank.Config)) *rerank.Client[meta] {
	t.Helper()
	host := httptest.NewServer(s)
	t.Cleanup(host.Close)
	var cfg rerank.Config
	cfg.BaseURL, cfg.APIKey, cfg.Model = host.URL+"/v1", "key", model
	if change != nil {
		change(&cfg)
	}
	client, err := rerank.New[meta](cfg)
	if err != nil {
		t.Fatal(err)
	}
	return client
}

// documents are three hits of an earlier search. The first and the last have the same text.
func documents() retrieval.ResultSet[meta] {
	hit := func(id, text string, page int, score float64) retrieval.Document[meta] {
		return retrieval.Document[meta]{ID: id, Content: text, Meta: meta{page}, Rank: page,
			Score: score, ScoreState: retrieval.ScorePresent, ScoreSemantics: "first"}
	}
	return retrieval.NewResultSet([]retrieval.Document[meta]{
		hit("a", "same text", 1, 3), hit("b", "other text", 2, 2), hit("c", "same text", 3, 1),
	}, retrieval.DocumentIDResolver[meta]{})
}

func ids(rs retrieval.ResultSet[meta]) string {
	var out []string
	for _, doc := range rs.Documents() {
		out = append(out, doc.ID)
	}
	return strings.Join(out, " ")
}

// unchanged tells whether an ordinary error returned the input with its old scores.
func unchanged(rs retrieval.ResultSet[meta]) bool {
	return reflect.DeepEqual(rs.Documents(), documents().Documents())
}

func TestRequest(t *testing.T) {
	for _, topN := range []int{0, 1, 5} {
		// Arrange
		s := &server{body: three}
		client := start(t, s, func(c *rerank.Config) { c.TopN = topN })

		// Act
		_, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "вопрос", documents())

		// Assert: every document is asked for, whatever TopN is.
		want := `{"model":"jina-reranker-v3.5","query":"вопрос","documents":["same text","other text","same text"],` +
			`"top_n":3,"max_doc_length":8192,"return_documents":false,"return_embeddings":false}`
		if err != nil || s.path != "POST /v1/rerank" || s.last != want || s.calls.Load() != 1 ||
			!slices.Equal(s.sent["Authorization"], []string{"Bearer key"}) {
			t.Fatalf("%v, %s\n got %s\nwant %s", err, s.path, s.last, want)
		}
	}
}

func TestOrderAndDocumentsAreRestored(t *testing.T) {
	// Arrange
	client := start(t, &server{body: three}, nil)

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert: documents with the same text keep their own identity and metadata.
	if err != nil || ids(out) != "c a b" {
		t.Fatalf("%s, %v", ids(out), err)
	}
	for i, want := range []struct {
		page     int
		old, now float64
	}{{3, 1, 0.9}, {1, 3, 0.5}, {2, 2, 0.1}} {
		doc := out.Documents()[i]
		history := []retrieval.ScoreObservation{
			{DocumentID: doc.ID, Value: want.old, State: retrieval.ScorePresent, Semantics: "first"},
		}
		if doc.Meta.Page != want.page || doc.Score != want.now || doc.ScoreState != retrieval.ScorePresent ||
			doc.ScoreSemantics != "rerank.jina.jina-reranker-v3.5" || doc.Rank != i+1 || !reflect.DeepEqual(doc.ScoreHistory, history) {
			t.Errorf("place %d: %+v", i+1, doc)
		}
	}
}

func TestDocumentWithoutAnOldScore(t *testing.T) {
	// Arrange
	docs := retrieval.NewResultSet([]retrieval.Document[meta]{{ID: "a", Content: "text"}}, nil)
	client := start(t, &server{body: answer(`[{"index":0,"relevance_score":0}]`)}, nil)

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", docs)

	// Assert: a received zero is a score, and no old score is invented.
	if err != nil || out.Documents()[0].ScoreState != retrieval.ScorePresent ||
		len(out.Documents()[0].ScoreHistory) != 0 {
		t.Fatalf("%+v, %v", out.Documents(), err)
	}
}

func TestRerankPartialConformance(t *testing.T) {
	contracttest.RunRerankPartialSuite(t, func(t *testing.T) contracttest.QueryRerankerLike[contracttest.StructMeta] {
		t.Helper()
		client, err := rerank.New[contracttest.StructMeta](rerank.Config{
			APIKey: "key", BaseURL: "http://localhost:1", Model: model,
		})
		if err != nil {
			t.Fatal(err)
		}
		return client
	})
}

func TestTextsAreSentAsTheyAre(t *testing.T) {
	// Arrange
	s := &server{body: `{"results":[{"index":0,"relevance_score":0.5}]}`}
	docs := retrieval.NewResultSet([]retrieval.Document[meta]{{ID: "a", Content: "  text\t "}},
		retrieval.DocumentIDResolver[meta]{})

	// Act
	_, err := start(t, s, nil).Rerank(t.Context(), retrieval.UnrestrictedRead(), " what? ", docs)

	// Assert
	if err != nil || !strings.Contains(s.last, `"query":" what? ","documents":["  text\t "]`) {
		t.Fatalf("%v\n%s", err, s.last)
	}
}

func TestOnlyValidDocumentsComeBack(t *testing.T) {
	for _, limit := range []int{32, 3, 2} { // With 3 and 2 the set is also too large.
		// Arrange: the invalid document is the first one.
		docs := append([]retrieval.Document[meta]{{ID: "", Content: "text"}}, documents().Documents()...)
		docs = append(docs, retrieval.Document[meta]{ID: "d", Content: "text", Rank: -1}) // Not the first defect.
		s := &server{body: three}
		client := start(t, s, func(c *rerank.Config) { c.Limits.MaxInputs = limit })

		// Act
		out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q",
			retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[meta]{}))

		// Assert
		if !errors.Is(err, ragy.ErrProtocol) || !errors.Is(err, ragy.ErrMissingID) || !unchanged(out) ||
			s.calls.Load() != 0 {
			t.Fatalf("limit %d: %+v, %v, %d calls", limit, out.Documents(), err, s.calls.Load())
		}
	}
}

func TestResolverOfTheSetIsKept(t *testing.T) {
	// Arrange
	resolver := contracttest.ContentMergeResolver[meta]{}
	docs := retrieval.NewResultSet([]retrieval.Document[meta]{{ID: "a", Content: "text"}}, resolver)
	client := start(t, &server{body: answer(`[{"index":0,"relevance_score":0.5}]`)}, nil)

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", docs)

	// Assert
	if err != nil || retrieval.ResolverFor(out) != retrieval.IdentityResolver[meta](resolver) {
		t.Fatalf("%T, %v", retrieval.ResolverFor(out), err)
	}
}

func TestInputIsNotChanged(t *testing.T) {
	// Arrange: a result set of the host may give out its own slice.
	input := sharedSet{documents(), documents().Documents()}

	// Act
	out, err := start(t, &server{body: three}, nil).
		Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", input)

	// Assert
	if err != nil || ids(out) != "c a b" || !unchanged(input) {
		t.Fatalf("%+v, %v", input.Documents(), err)
	}
}

type sharedSet struct {
	retrieval.ResultSet[meta]

	docs []retrieval.Document[meta]
}

func (s sharedSet) Documents() []retrieval.Document[meta] { return s.docs }

func TestScores(t *testing.T) {
	for name, c := range map[string]struct {
		scores [3]string
		order  string
	}{
		"negative and zero": {[3]string{"-0.03", "0", "-0.01"}, "b c a"},
		"all negative":      {[3]string{"-3", "-2", "-1"}, "c b a"},
		"equal":             {[3]string{"0.5", "0.5", "0.5"}, "a b c"},
		"equal pair":        {[3]string{"0.5", "0.9", "0.5"}, "b a c"},
		"zero":              {[3]string{"0", "0", "1"}, "c a b"},
		"exponent":          {[3]string{"1e-7", "2E-7", "0.0"}, "b a c"},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange: the service lists the documents from the last to the first.
			body := answer(fmt.Sprintf(
				`[{"index":2,"relevance_score":%s},{"index":1,"relevance_score":%s},{"index":0,"relevance_score":%s}]`,
				c.scores[2], c.scores[1], c.scores[0]))
			client := start(t, &server{body: body}, nil)

			// Act
			out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

			// Assert
			if err != nil || ids(out) != c.order {
				t.Fatalf("%q, want %q, %v", ids(out), c.order, err)
			}
			for _, doc := range out.Documents() {
				want, _ := strconv.ParseFloat(c.scores[doc.Meta.Page-1], 64)
				if doc.Score != want || doc.ScoreState != retrieval.ScorePresent || doc.ScoreSemantics != rerank.Score {
					t.Errorf("%s: %v %s, want %v", doc.ID, doc.Score, doc.ScoreSemantics, want)
				}
			}
		})
	}
}

func TestTopN(t *testing.T) {
	for n, want := range []string{"c a b", "c", "c a", "c a b", "c a b"} {
		// Arrange
		s := &server{body: three}
		client := start(t, s, func(c *rerank.Config) { c.TopN = n })

		// Act
		out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

		// Assert: the service still scores every document.
		if err != nil || ids(out) != want ||
			!strings.Contains(s.last, `"documents":["same text","other text","same text"],"top_n":3,`) {
			t.Errorf("%d: %q, want %q, %v, sent %s", n, ids(out), want, err, s.last)
		}
	}
}

func TestDamagedAnswer(t *testing.T) {
	const rest = `{"index":0,"relevance_score":0.5},{"index":1,"relevance_score":0.1}`
	unknown := embedding.Usage{}
	for name, c := range map[string]struct {
		body  string
		usage embedding.Usage
	}{
		"empty":            {``, unknown},
		"null":             {`null`, unknown},
		"array":            {results, unknown},
		"cut":              {three[:len(three)-1], unknown},
		"tail":             {three + `[]`, unknown},
		"NaN":              {answer(`[{"index":2,"relevance_score":NaN},` + rest + `]`), unknown},
		"no results":       {`{"model":"` + model + `","usage":{"total_tokens":17}}`, counted()},
		"null results":     {answer(`null`), counted()},
		"empty array":      {answer(`[]`), counted()},
		"object":           {answer(`{"index":0,"relevance_score":0.5}`), counted()},
		"missing document": {answer(`[` + rest + `]`), counted()},
		"extra document": {answer(`[{"index":2,"relevance_score":0.9},{"index":2,"relevance_score":0.9},` + rest + `]`),
			counted()},
		"repeated index":   {answer(`[{"index":1,"relevance_score":0.9},` + rest + `]`), counted()},
		"negative index":   {answer(`[{"index":-1,"relevance_score":0.9},` + rest + `]`), counted()},
		"index too large":  {answer(`[{"index":3,"relevance_score":0.9},` + rest + `]`), counted()},
		"no index":         {answer(`[{"relevance_score":0.9},` + rest + `]`), counted()},
		"null index":       {answer(`[{"index":null,"relevance_score":0.9},` + rest + `]`), counted()},
		"text index":       {answer(`[{"index":"2","relevance_score":0.9},` + rest + `]`), counted()},
		"fraction index":   {answer(`[{"index":2.5,"relevance_score":0.9},` + rest + `]`), counted()},
		"no score":         {answer(`[{"index":2},` + rest + `]`), counted()},
		"null score":       {answer(`[{"index":2,"relevance_score":null},` + rest + `]`), counted()},
		"text score":       {answer(`[{"index":2,"relevance_score":"0.9"},` + rest + `]`), counted()},
		"infinite score":   {answer(`[{"index":2,"relevance_score":1e999},` + rest + `]`), counted()},
		"null item":        {answer(`[null,` + rest + `]`), counted()},
		"another model":    {strings.Replace(three, "v3.5", "v3", 1), counted()},
		"empty model":      {strings.Replace(three, model, "", 1), counted()},
		"model not a text": {strings.Replace(three, `"`+model+`"`, "3", 1), counted()},
		"negative tokens":  {strings.Replace(three, "17", "-17", 1), unknown},
		"fraction tokens":  {strings.Replace(three, "17", "1.5", 1), unknown},
		"text tokens":      {strings.Replace(three, "17", `"17"`, 1), unknown},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := &server{body: c.body}
			client := start(t, s, func(c *rerank.Config) { c.TopN = 1 })

			// Act
			out, err := client.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

			// Assert: no new score is left, no document is lost and the counted tokens are kept.
			if !errors.Is(err, ragy.ErrProtocol) || !unchanged(out.Documents) || out.Usage != c.usage ||
				s.calls.Load() != 1 {
				t.Fatalf("%+v, %v, %d calls", out, err, s.calls.Load())
			}
		})
	}
}

func TestUnknownFieldsAreAccepted(t *testing.T) {
	// Arrange
	body := strings.ReplaceAll(three, `"relevance_score"`, `"document":"private","new":{"a":[1]},"relevance_score"`)

	// Act
	out, err := start(t, &server{body: body}, nil).
		Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert: the text comes from the input, never from the answer.
	if err != nil || ids(out) != "c a b" || out.Documents()[0].Content != "same text" {
		t.Fatalf("%+v, %v", out.Documents(), err)
	}
}

func TestAnswerSize(t *testing.T) {
	for size, want := range map[int]error{len(three): nil, len(three) - 1: ragy.ErrProtocol} {
		// Arrange
		client := start(t, &server{body: three}, func(c *rerank.Config) { c.Limits.MaxResponseBytes = int64(size) })

		// Act
		_, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

		// Assert
		if !errors.Is(err, want) {
			t.Errorf("%d: %v, want %v", size, err, want)
		}
	}
}

func TestUsage(t *testing.T) {
	for name, c := range map[string]struct {
		body string
		want embedding.Usage
	}{
		"counted":  {three, counted()},
		"zero":     {strings.Replace(three, "17", "0", 1), embedding.Usage{InputTokensKnown: true}},
		"null":     {strings.Replace(three, "17", "null", 1), embedding.Usage{}},
		"no usage": {strings.Replace(three, `"usage":{"total_tokens":17},`, "", 1), embedding.Usage{}},
		"no model": {strings.Replace(three, `"model":"`+model+`",`, "", 1), counted()},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			client := start(t, &server{body: c.body}, nil)

			// Act
			out, err := client.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

			// Assert: a missing counter is unknown, which is not a zero.
			if err != nil || out.Usage != c.want || ids(out.Documents) != "c a b" {
				t.Fatalf("%+v, %v", out, err)
			}
		})
	}
}

func TestRejectedBeforeTheNetwork(t *testing.T) {
	limits := func(l embedding.Limits) func(*rerank.Config) {
		return func(c *rerank.Config) { c.Limits = l }
	}
	many := func(n int) retrieval.ResultSet[meta] {
		docs := make([]retrieval.Document[meta], n)
		for i := range docs {
			docs[i] = retrieval.Document[meta]{ID: strconv.Itoa(i), Content: "text"}
		}
		return retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[meta]{})
	}
	one := func(id, text string) retrieval.ResultSet[meta] {
		return retrieval.NewResultSet([]retrieval.Document[meta]{{ID: id, Content: text}}, nil)
	}
	for name, c := range map[string]struct {
		change func(*rerank.Config)
		query  string
		docs   retrieval.ResultSet[meta]
		want   error
		kept   int
	}{
		"blank query":        {nil, " \n", documents(), ragy.ErrEmptyText, 0},
		"no documents":       {nil, "q", many(0), nil, 0},
		"nil documents":      {nil, "q", nil, nil, 0},
		"typed nil":          {nil, "q", (*sharedSet)(nil), nil, 0},
		"set without texts":  {nil, "q", sharedSet{documents(), nil}, nil, 0},
		"129 documents":      {nil, "q", many(129), ragy.ErrInvalidArgument, 129},
		"documents":          {limits(embedding.Limits{MaxInputs: 2}), "q", documents(), ragy.ErrInvalidArgument, 3},
		"bytes with query":   {limits(embedding.Limits{MaxInputBytes: 28}), "q", documents(), ragy.ErrInvalidArgument, 3},
		"request bytes":      {limits(embedding.Limits{MaxRequestBytes: 40}), "q", documents(), ragy.ErrInvalidArgument, 3},
		"blank document":     {nil, "q", one("a", " "), ragy.ErrInvalidArgument, 1},
		"damaged document":   {nil, "q", one("a", "\xff"), ragy.ErrInvalidArgument, 1},
		"damaged query":      {nil, "\xff", documents(), ragy.ErrInvalidArgument, 3},
		"document has no ID": {nil, "q", one("", "text"), ragy.ErrMissingID, 0},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := &server{body: three}
			client := start(t, s, c.change)

			// Act
			out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), c.query, c.docs)

			// Assert
			if !errors.Is(err, c.want) || out.Len() != c.kept || s.calls.Load() != 0 {
				t.Fatalf("%d documents, %v, %d calls", out.Len(), err, s.calls.Load())
			}
		})
	}
}

func TestDocumentThatIsNotFitForDelivery(t *testing.T) {
	// Arrange
	const text = "Reset a password. "
	mapping, err := source.OriginalText(source.Locator{
		Kind: source.TextLocation, Span: source.ByteSpan{Start: 0, End: len(text)},
		Reference: source.Reference{
			Namespace: "n", Source: "s", Revision: "r", Transformation: "t",
			AccessFingerprint: "f", Artifact: "a", Representation: "text",
		},
	}, text)
	if err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]struct {
		change func(*retrieval.Document[meta])
		want   error
		calls  int64
	}{
		"unchanged":                 {func(*retrieval.Document[meta]) {}, nil, 1},
		"text cut after the search": {func(d *retrieval.Document[meta]) { d.Content = text[:5] }, ragy.ErrProtocol, 0},
		"negative rank":             {func(d *retrieval.Document[meta]) { d.Rank = -1 }, ragy.ErrProtocol, 0},
		"damaged score history": {func(d *retrieval.Document[meta]) {
			d.ScoreHistory = []retrieval.ScoreObservation{{DocumentID: "", State: retrieval.ScorePresent, Semantics: "first", Value: 1}}
		}, ragy.ErrProtocol, 0},
		"damaged support": {func(d *retrieval.Document[meta]) {
			d.SourceSupports = make([]source.Locator, 1)
		}, ragy.ErrProtocol, 0},
		"score is not finite": {func(d *retrieval.Document[meta]) {
			d.Score, d.ScoreState, d.ScoreSemantics = math.NaN(), retrieval.ScorePresent, "first"
		}, ragy.ErrProtocol, 0},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			doc := retrieval.Document[meta]{ID: "a", Content: text, SourceMapping: mapping}
			c.change(&doc)
			s := &server{body: answer(`[{"index":0,"relevance_score":1}]`)}

			// Act
			out, err := start(t, s, nil).Rerank(t.Context(), retrieval.UnrestrictedRead(), "q",
				retrieval.NewResultSet([]retrieval.Document[meta]{doc}, retrieval.DocumentIDResolver[meta]{}))

			// Assert
			if !errors.Is(err, c.want) || s.calls.Load() != c.calls || int64(out.Len()) != c.calls {
				t.Fatalf("%d documents, %v, %d calls", out.Len(), err, s.calls.Load())
			}
		})
	}
}

func TestFirstFailureWins(t *testing.T) {
	invalid := retrieval.Document[meta]{ID: "", Content: "text"}
	blank := retrieval.Document[meta]{ID: "blank", Content: " "}
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	for name, c := range map[string]struct {
		ctx   context.Context
		query string
		docs  []retrieval.Document[meta]
		want  error
		kept  int
	}{
		"cancellation before a blank question":     {cancelled, " ", nil, context.Canceled, 0},
		"cancellation before an invalid document":  {cancelled, "q", []retrieval.Document[meta]{invalid}, context.Canceled, 0},
		"blank question before no documents":       {t.Context(), " ", nil, ragy.ErrEmptyText, 0},
		"blank question before an invalid one":     {t.Context(), " ", []retrieval.Document[meta]{invalid}, ragy.ErrEmptyText, 0},
		"invalid document before the limit":        {t.Context(), "q", []retrieval.Document[meta]{blank, invalid}, ragy.ErrProtocol, 1},
		"the limit and a blank document, all kept": {t.Context(), "q", []retrieval.Document[meta]{blank, blank}, ragy.ErrInvalidArgument, 2},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := &server{body: three}
			client := start(t, s, func(c *rerank.Config) { c.Limits.MaxInputs = 1 })

			// Act
			out, err := client.Rerank(c.ctx, retrieval.UnrestrictedRead(), c.query,
				retrieval.NewResultSet(c.docs, retrieval.DocumentIDResolver[meta]{}))

			// Assert
			later := c.ctx.Err() != nil && (errors.Is(err, ragy.ErrEmptyText) || errors.Is(err, ragy.ErrMissingID))
			if !errors.Is(err, c.want) || later || out.Len() != c.kept || s.calls.Load() != 0 {
				t.Fatalf("%d documents, %v, %d calls", out.Len(), err, s.calls.Load())
			}
		})
	}
}

func TestEqualScoresOfAFullBatch(t *testing.T) {
	// Arrange: a short list would hide an unstable sort.
	const count = 32
	docs := make([]retrieval.Document[meta], count)
	items, want := make([]string, count), make([]string, count)
	for i := range docs {
		id := strconv.Itoa(i)
		docs[i] = retrieval.Document[meta]{ID: id, Content: "text"}
		items[count-1-i], want[i] = `{"index":`+id+`,"relevance_score":`+strconv.Itoa(-(i%2))+`}`, id
	}
	slices.SortStableFunc(want, func(a, b string) int {
		x, _ := strconv.Atoi(a)
		y, _ := strconv.Atoi(b)
		return x%2 - y%2
	})
	client := start(t, &server{body: answer("[" + strings.Join(items, ",") + "]")}, nil)

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q",
		retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[meta]{}))

	// Assert
	if err != nil || ids(out) != strings.Join(want, " ") {
		t.Fatalf("%s, %v", ids(out), err)
	}
}

func TestLimitOfTheAnswer(t *testing.T) {
	for limit, want := range map[int]error{len(three) + 1: nil, len(three): ragy.ErrProtocol} {
		// Arrange: the answer itself fits, the space after it may not.
		client := start(
			t,
			&server{body: three + " "},
			func(c *rerank.Config) { c.Limits.MaxResponseBytes = int64(limit) },
		)

		// Act
		out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

		// Assert
		if !errors.Is(err, want) || (err != nil) != unchanged(out) {
			t.Errorf("%d: %s, %v, want %v", limit, ids(out), err, want)
		}
	}
}

func TestLimitsAreInclusive(t *testing.T) {
	// Arrange: 1 byte of the query and 28 bytes of the documents.
	client := start(t, &server{body: three}, func(c *rerank.Config) {
		c.Limits = embedding.Limits{MaxInputs: 3, MaxInputBytes: 29}
	})

	// Act
	_, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert
	if err != nil {
		t.Fatal(err)
	}
}

func TestConfig(t *testing.T) {
	for name, c := range map[string]struct {
		change func(*rerank.Config)
		want   error
	}{
		"no key":          {func(c *rerank.Config) { c.APIKey = "" }, ragy.ErrInvalidArgument},
		"blank key":       {func(c *rerank.Config) { c.APIKey = " " }, ragy.ErrInvalidArgument},
		"key with a line": {func(c *rerank.Config) { c.APIKey = "key-secret\nX: 1" }, ragy.ErrInvalidArgument},
		"no model":        {func(c *rerank.Config) { c.Model = "" }, ragy.ErrInvalidArgument},
		"older model":     {func(c *rerank.Config) { c.Model = "jina-reranker-v3" }, ragy.ErrUnsupported},
		"image model":     {func(c *rerank.Config) { c.Model = "jina-reranker-m0" }, ragy.ErrUnsupported},
		"model in capitals": {func(c *rerank.Config) { c.Model = strings.ToUpper(model) },
			ragy.ErrUnsupported},
		"negative top n": {func(c *rerank.Config) { c.TopN = -1 }, ragy.ErrInvalidArgument},
		"negative limit": {func(c *rerank.Config) { c.Limits.MaxInputs = -1 }, ragy.ErrInvalidArgument},
		"scheme":         {func(c *rerank.Config) { c.BaseURL = "ftp://localhost" }, ragy.ErrInvalidArgument},
		"credentials": {func(c *rerank.Config) { c.BaseURL = "http://key-secret@localhost" },
			ragy.ErrInvalidArgument},
		"query": {func(c *rerank.Config) { c.BaseURL = "http://localhost?key=key-secret" },
			ragy.ErrInvalidArgument},
		"nil client": {func(c *rerank.Config) { c.HTTPClient = (*http.Client)(nil) }, ragy.ErrInvalidArgument},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			cfg := rerank.Config{APIKey: "key", Model: model}
			c.change(&cfg)

			// Act
			client, err := rerank.New[meta](cfg)

			// Assert
			if !errors.Is(err, c.want) || client != nil || strings.Contains(err.Error(), "secret") {
				t.Fatalf("%v, %v", client, err)
			}
		})
	}
}

func TestDefaultAddress(t *testing.T) {
	// Arrange
	var address string
	client, err := rerank.New[meta](rerank.Config{
		APIKey: "key", Model: model, HTTPClient: transport(func(r *http.Request) (*http.Response, error) {
			address = r.URL.String()
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(three))}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}

	// Act
	_, err = client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert
	if err != nil || address != "https://api.jina.ai/v1/rerank" || rerank.DefaultBaseURL != "https://api.jina.ai/v1" {
		t.Fatalf("%q, %v", address, err)
	}
}

func TestZeroClient(t *testing.T) {
	var missing *rerank.Client[meta]
	for _, client := range []*rerank.Client[meta]{missing, {}} {
		// Act
		out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

		// Assert
		if !errors.Is(err, ragy.ErrInvalidArgument) || !out.IsEmpty() {
			t.Fatalf("%v, %v", out, err)
		}
	}
}

func TestEnvironmentIsNotUsed(t *testing.T) {
	// Arrange
	other := &server{body: three}
	otherHost := httptest.NewServer(other)
	defer otherHost.Close()
	t.Setenv("JINA_API_KEY", "env-secret")
	t.Setenv("JINA_BASE_URL", otherHost.URL)
	s := &server{body: three}

	// Act
	_, err := start(t, s, nil).Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())
	_, noKey := rerank.New[meta](rerank.Config{Model: model})

	// Assert
	if err != nil || other.calls.Load() != 0 || s.sent.Get("Authorization") != "Bearer key" ||
		!errors.Is(noKey, ragy.ErrInvalidArgument) {
		t.Fatalf("%v, %v, %d calls, %v", err, s.sent, other.calls.Load(), noKey)
	}
}

func TestFailureIsOneCallWithoutSecrets(t *testing.T) {
	other := &server{body: three}
	otherHost := httptest.NewServer(other)
	defer otherHost.Close()
	for status, want := range map[int]error{
		301: ragy.ErrProtocol, 302: ragy.ErrProtocol, 307: ragy.ErrProtocol, 308: ragy.ErrProtocol,
		400: ragy.ErrInvalidArgument, 401: ragy.ErrInvalidArgument, 413: ragy.ErrInvalidArgument,
		422: ragy.ErrInvalidArgument, 424: ragy.ErrInvalidArgument, 429: ragy.ErrUnavailable,
		500: ragy.ErrUnavailable, 503: ragy.ErrUnavailable,
	} {
		// Arrange
		s := &server{status: status, body: `{"error":"text-secret","error_type":"validation"}`,
			header: http.Header{"Location": {otherHost.URL}, "Retry-After": {"0"}}}
		host := &http.Client{}
		client := start(t, s, func(c *rerank.Config) { c.APIKey, c.HTTPClient = "key-secret", host })

		// Act
		out, err := client.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "text-secret", documents())

		// Assert
		if !errors.Is(err, want) || !unchanged(out.Documents) || out.Usage != (embedding.Usage{}) ||
			s.calls.Load() != 1 || other.calls.Load() != 0 {
			t.Fatalf("%d: %+v, %v, %d calls, %d to another host", status, out, err, s.calls.Load(), other.calls.Load())
		}
		if text := err.Error(); strings.Contains(text, "secret") || strings.Contains(text, "127.0.0.1") {
			t.Fatalf("%d: private data in %q", status, text)
		}
		if host.CheckRedirect != nil {
			t.Fatal("the client of the host is changed")
		}
	}
}

func TestBrokenLocation(t *testing.T) {
	for _, location := range []string{"%zz", "http://[::1"} {
		// Arrange
		s := &server{status: http.StatusFound, body: three, header: http.Header{"Location": {location}}}
		client := start(t, s, nil)

		// Act
		out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

		// Assert: net/http fails before the answer reaches the adapter.
		if !errors.Is(err, ragy.ErrUnavailable) || !unchanged(out) || s.calls.Load() != 1 ||
			strings.Contains(err.Error(), location) {
			t.Errorf("%q: %d documents, %v, %d calls", location, out.Len(), err, s.calls.Load())
		}
	}
}

func TestWholeAnswerWithAnotherStatus(t *testing.T) {
	for status, want := range map[int]error{
		200: nil, 201: nil, 299: nil, 300: ragy.ErrProtocol, 302: ragy.ErrProtocol, 304: ragy.ErrProtocol,
	} {
		// Arrange
		client := start(t, &server{status: status, body: three}, nil)

		// Act
		out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

		// Assert
		if !errors.Is(err, want) || (err == nil) != (ids(out) == "c a b") || (err != nil) != unchanged(out) {
			t.Errorf("%d: %s, %v, want %v", status, ids(out), err, want)
		}
	}
}

func TestServerIsNotRunning(t *testing.T) {
	// Arrange
	host := httptest.NewServer(&server{})
	address := host.URL
	host.Close()
	client, err := rerank.New[meta](rerank.Config{APIKey: "key", Model: model, BaseURL: address})
	if err != nil {
		t.Fatal(err)
	}

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert
	if !errors.Is(err, ragy.ErrUnavailable) || !unchanged(out) || strings.Contains(err.Error(), "127.0.0.1") {
		t.Fatalf("%v, %v", out, err)
	}
}

func TestTimeoutAndCancellation(t *testing.T) {
	for name, c := range map[string]struct {
		limit time.Duration
		stop  bool
		want  error
	}{
		"limit of the adapter": {30 * time.Millisecond, false, context.DeadlineExceeded},
		"cancelled by caller":  {time.Minute, true, context.Canceled},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			s := &server{body: three, delay: time.Minute}
			if c.stop {
				s.during = cancel
			}
			client := start(t, s, func(cfg *rerank.Config) { cfg.Limits.Timeout = c.limit })

			// Act
			out, err := client.Rerank(ctx, retrieval.UnrestrictedRead(), "q", documents())

			// Assert
			if !errors.Is(err, c.want) || !out.IsEmpty() || s.calls.Load() != 1 {
				t.Fatalf("%d documents, %v, %d calls", out.Len(), err, s.calls.Load())
			}
		})
	}
}

func TestTimeoutOfTheHostClient(t *testing.T) {
	// Arrange
	s := &server{body: three, delay: time.Minute}
	client := start(t, s, func(c *rerank.Config) { c.HTTPClient = &http.Client{Timeout: 30 * time.Millisecond} })

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert: the call of the caller is still alive, so this is an ordinary error.
	if !errors.Is(err, context.DeadlineExceeded) || !unchanged(out) || s.calls.Load() != 1 {
		t.Fatalf("%d documents, %v, %d calls", out.Len(), err, s.calls.Load())
	}
}

func TestTLSTimeoutOfTheHostClient(t *testing.T) {
	// Arrange: the server accepts the connection and stays silent.
	var lc net.ListenConfig
	silent, err := lc.Listen(t.Context(), "tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = silent.Close() })
	transport := &http.Transport{TLSHandshakeTimeout: 30 * time.Millisecond}
	t.Cleanup(transport.CloseIdleConnections)
	client, err := rerank.New[meta](rerank.Config{
		APIKey:     "key",
		Model:      model,
		BaseURL:    "https://" + silent.Addr().String(),
		HTTPClient: &http.Client{Transport: transport},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert: this error of net/http does not match context.DeadlineExceeded.
	if !errors.Is(err, ragy.ErrUnavailable) || errors.Is(err, context.DeadlineExceeded) || !unchanged(out) {
		t.Fatalf("%d documents, %v", out.Len(), err)
	}
}

func TestCancellationInsideTheHostClient(t *testing.T) {
	// Arrange
	client := start(t, &server{}, func(c *rerank.Config) {
		c.HTTPClient = transport(func(*http.Request) (*http.Response, error) { return nil, context.Canceled })
	})

	// Act
	out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

	// Assert
	if !errors.Is(err, context.Canceled) || !unchanged(out) {
		t.Fatalf("%d documents, %v", out.Len(), err)
	}
}

func TestCancelledBeforeTheCall(t *testing.T) {
	// Arrange
	s := &server{body: three}
	client := start(t, s, nil)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	// Act
	out, err := client.Rerank(ctx, retrieval.UnrestrictedRead(), "q", documents())

	// Assert
	if !errors.Is(err, context.Canceled) || !out.IsEmpty() || s.calls.Load() != 0 {
		t.Fatalf("%v, %v, %d calls", out, err, s.calls.Load())
	}
}

type transport func(*http.Request) (*http.Response, error)

func (f transport) Do(r *http.Request) (*http.Response, error) { return f(r) }

type trackedBody struct {
	io.Reader

	closed  atomic.Int64
	atEnd   func()
	atClose func()
}

func (b *trackedBody) Read(p []byte) (int, error) {
	n, err := b.Reader.Read(p)
	if err != nil && b.atEnd != nil {
		b.atEnd()
	}
	return n, err
}

func (b *trackedBody) Close() error {
	b.closed.Add(1)
	if b.atClose != nil {
		b.atClose()
	}
	return nil
}

func TestBodyIsClosed(t *testing.T) {
	for name, c := range map[string]struct {
		status int
		body   io.Reader
		want   error
	}{
		"answer":  {200, strings.NewReader(three), nil},
		"damaged": {200, strings.NewReader(`{`), ragy.ErrProtocol},
		"broken":  {200, io.MultiReader(strings.NewReader(`{`), brokenReader{}), ragy.ErrProtocol},
		"refused": {422, strings.NewReader(`{}`), ragy.ErrInvalidArgument},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			body := &trackedBody{Reader: c.body}
			client := start(t, &server{}, func(cfg *rerank.Config) {
				cfg.HTTPClient = transport(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: c.status, Body: body}, nil
				})
			})

			// Act
			_, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", documents())

			// Assert
			if !errors.Is(err, c.want) || body.closed.Load() != 1 {
				t.Fatalf("%v, closed %d times", err, body.closed.Load())
			}
		})
	}
}

type brokenReader struct{}

func (brokenReader) Read([]byte) (int, error) { return 0, errors.New("connection reset: secret") }

func TestCancellationWithTheAnswer(t *testing.T) {
	for name, c := range map[string]struct {
		body func(context.CancelFunc) *trackedBody
		want embedding.Usage
	}{
		"at the end of the body": {func(cancel context.CancelFunc) *trackedBody {
			return &trackedBody{Reader: strings.NewReader(three), atEnd: cancel}
		}, embedding.Usage{}},
		"after the whole answer": {func(cancel context.CancelFunc) *trackedBody {
			return &trackedBody{Reader: strings.NewReader(three), atClose: cancel}
		}, counted()},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			client := start(t, &server{}, func(cfg *rerank.Config) {
				cfg.HTTPClient = transport(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: http.StatusOK, Body: c.body(cancel)}, nil
				})
			})

			// Act
			out, err := client.RerankWithUsage(ctx, retrieval.UnrestrictedRead(), "q", documents())

			// Assert: the tokens of an answer that was read are reported.
			if !errors.Is(err, context.Canceled) || !out.Documents.IsEmpty() || out.Usage != c.want {
				t.Fatalf("%+v, %v", out, err)
			}
		})
	}
}

func TestParallelCallsKeepTheirAnswers(t *testing.T) {
	// Arrange: the score depends on the text, so a mixed answer is visible.
	client := start(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Documents []string `json:"documents"`
		}
		_ = json.NewDecoder(r.Body).Decode(&request)
		_, _ = fmt.Fprintf(w, answer(`[{"index":0,"relevance_score":%s}]`), request.Documents[0])
	}), nil)
	var group sync.WaitGroup
	for i := range 32 {
		group.Go(func() {
			docs := retrieval.NewResultSet([]retrieval.Document[meta]{{ID: "a", Content: strconv.Itoa(i)}}, nil)

			// Act
			out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", docs)

			// Assert
			if err != nil || out.Documents()[0].Score != float64(i) {
				t.Errorf("%d: %+v, %v", i, out.Documents(), err)
			}
		})
	}
	group.Wait()
}

func scoped(t *testing.T, revoked *atomic.Bool) access.Binding {
	t.Helper()
	fields := filter.NewSchema()
	group, err := fields.String("group")
	if err != nil {
		t.Fatal(err)
	}
	schema, err := fields.Build()
	if err != nil {
		t.Fatal(err)
	}
	builder, err := filter.NewBuilder(schema)
	if err != nil {
		t.Fatal(err)
	}
	mandatory, err := filter.Eq(builder, group, "a").Build()
	if err != nil {
		t.Fatal(err)
	}
	now := time.Unix(100, 0)
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{Identity: "reader", PolicyEpoch: 1, IssuedAt: now, ExpiresAt: now.Add(time.Minute)},
		Schema:   schema, Mandatory: mandatory, Publication: access.CurrentPublication(),
		Now: func() time.Time { return now },
		Authority: access.AuthorityFunc(func(context.Context, access.Snapshot) error {
			if revoked.Load() {
				return errors.New("revoked")
			}
			return nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	return read
}

func TestRevokedRead(t *testing.T) {
	for name, c := range map[string]struct {
		status        int
		before        bool
		calls         int64
		body          string
		alsoCancelled bool
		usage         embedding.Usage
	}{
		"before the call":     {200, true, 0, three, false, embedding.Usage{}},
		"during the call":     {200, false, 1, three, false, counted()},
		"with a damaged body": {200, false, 1, answer(`[]`), false, counted()},
		"with a refused call": {503, false, 1, `{}`, false, embedding.Usage{}},
		"with a cancellation": {200, false, 1, three, true, embedding.Usage{}},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			var revoked atomic.Bool
			revoked.Store(c.before)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			s := &server{status: c.status, body: c.body, during: func() {
				revoked.Store(true)
				if c.alsoCancelled {
					cancel()
				}
			}}
			client := start(t, s, nil)

			// Act
			out, err := client.RerankWithUsage(ctx, scoped(t, &revoked), "q", documents())

			// Assert: nothing is sent without the right to read and nothing is delivered after its loss.
			if !access.IsProtectionFailure(err) || !out.Documents.IsEmpty() || out.Usage != c.usage ||
				s.calls.Load() != c.calls {
				t.Fatalf("%+v, %v, %d calls", out, err, s.calls.Load())
			}
		})
	}
}

func TestRevokedWhileThePayloadIsPrepared(t *testing.T) {
	// Arrange: the right is lost after the first check, so the second one must stop the call.
	var revoked atomic.Bool
	s := &server{body: three}
	client := start(t, s, nil)
	docs := revokingSet{documents(), func() { revoked.Store(true) }}

	// Act
	out, err := client.Rerank(t.Context(), scoped(t, &revoked), "q", docs)

	// Assert
	if !access.IsProtectionFailure(err) || !out.IsEmpty() || s.calls.Load() != 0 {
		t.Fatalf("%d documents, %v, %d calls", out.Len(), err, s.calls.Load())
	}
}

type revokingSet struct {
	retrieval.ResultSet[meta]

	revoke func()
}

func (s revokingSet) Documents() []retrieval.Document[meta] {
	s.revoke()
	return s.ResultSet.Documents()
}
