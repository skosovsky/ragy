package rerank

import (
	"context"
	"errors"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/cohere-ai/cohere-go/v2/core"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/contracttest"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lexical"
	"github.com/skosovsky/ragy/retrieval"
)

// Sources checked 2026-12-23: https://docs.cohere.com/v2/reference/rerank and
// https://docs.cohere.com/v2/changelog/rerank-v5. These fixtures do not attest a live service.
func v5Models() []string { return []string{"rerank-v5.0-fast", "rerank-v5.0-pro"} }

type part struct {
	Tenant string `json:"tenant"`
	Page   int    `json:"-"` // not in the schema of the index
}

// service answers every call with one status and body and keeps the last request.
type service struct {
	status int
	header http.Header
	body   string
	calls  atomic.Int64
	last   string
}

func (s *service) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.calls.Add(1)
	body, _ := io.ReadAll(r.Body)
	s.last = r.Method + " " + r.URL.Path + " " + r.Header.Get("Authorization") + "\n" + strings.TrimSpace(string(body))
	maps.Copy(w.Header(), s.header)
	if s.status != 0 {
		w.WriteHeader(s.status)
	}
	_, _ = io.WriteString(w, s.body)
}

func rankerOf(t *testing.T, s *service, model string, limits embedding.Limits) *Client[part] {
	t.Helper()
	server := httptest.NewServer(s)
	t.Cleanup(server.Close)
	c, err := New[part](Config{SDK: newSDK("fixture-key", server.URL, nil), Model: model, Limits: limits})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// pages are three documents, two of them with the same text.
func pages() retrieval.ResultSet[part] {
	return retrieval.NewResultSet([]retrieval.Document[part]{
		{ID: "a", Content: "same text", Meta: part{"a", 1}, Score: 0.7,
			ScoreState: retrieval.ScorePresent, ScoreSemantics: "fixture"},
		{ID: "b", Content: "same text", Meta: part{"a", 2}},
		{ID: "c", Content: "другой текст", Meta: part{"a", 3}},
	}, retrieval.DocumentIDResolver[part]{})
}

func ids(rs retrieval.ResultSet[part]) string {
	var out []string
	for _, d := range rs.Documents() {
		out = append(out, d.ID)
	}
	return strings.Join(out, "")
}

func TestV5RequestAndResult(t *testing.T) {
	for _, model := range v5Models() {
		t.Run(model, func(t *testing.T) {
			// Arrange
			s := &service{body: `{"id":"x","results":[{"index":2,"relevance_score":0.9},` +
				`{"index":1,"relevance_score":0.4},{"index":0,"relevance_score":0}],` +
				`"meta":{"api_version":{"version":"2"},"billed_units":{"search_units":1}}}`}
			c := rankerOf(t, s, model, embedding.Limits{})

			// Act
			out, err := c.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "question", pages())

			// Assert
			if err != nil {
				t.Fatal(err)
			}
			want := `POST /v2/rerank Bearer fixture-key` + "\n" + `{"model":"` + model +
				`","query":"question","documents":["same text","same text","другой текст"],"top_n":3}`
			if s.last != want || s.calls.Load() != 1 {
				t.Fatalf("%d calls, request\n%s\nwant\n%s", s.calls.Load(), s.last, want)
			}
			checkOriginals(t, out.Documents)
			if out.Usage != (embedding.Usage{BilledUnits: 1, BilledUnitsKnown: true}) {
				t.Fatalf("usage %+v", out.Usage)
			}
		})
	}
}

// checkOriginals expects pages in the reverse order with their identity, metadata and scores.
func checkOriginals(t *testing.T, rs retrieval.ResultSet[part]) {
	t.Helper()
	docs := rs.Documents()
	if ids(rs) != "cba" || docs[0].Meta.Page != 3 || docs[1].Meta.Page != 2 ||
		docs[2].Meta.Page != 1 {
		t.Fatalf("documents %+v", docs)
	}
	unscored := func(d retrieval.Document[part]) bool {
		return d.ScoreState != retrieval.ScorePresent || !ranked(d)
	}
	if slices.ContainsFunc(docs, unscored) {
		t.Fatalf("no score: %+v", docs)
	}
	last := docs[2]
	if last.Score != 0 || last.ScoreState != retrieval.ScorePresent ||
		last.ScoreSemantics != "rerank.model-native" ||
		len(last.ScoreHistory) != 1 ||
		last.ScoreHistory[0].Value != 0.7 {
		t.Fatalf("score zero is lost: %+v", last)
	}
}

func TestEqualScoresKeepTheInputOrder(t *testing.T) {
	for name, order := range map[string][3]string{
		"reverse answer": {"2", "1", "0"}, "mixed answer": {"1", "2", "0"}, "same answer": {"0", "1", "2"},
	} {
		var results []string
		for _, index := range order {
			results = append(results, `{"index":`+index+`,"relevance_score":0.5}`)
		}
		s := &service{body: `{"results":[` + strings.Join(results, ",") + `]}`}
		out, err := rankerOf(t, s, "rerank-v5.0-pro", embedding.Limits{}).
			Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", pages())
		if err != nil || ids(out) != "abc" {
			t.Errorf("%s: %q, %v", name, ids(out), err)
		}
	}
}

func ranked(d retrieval.Document[part]) bool { return d.ScoreSemantics == "rerank.model-native" }

func TestV5DamagedAnswerGivesNoRanking(t *testing.T) {
	const zero, one, two = `{"index":0,"relevance_score":0.1}`, `{"index":1,"relevance_score":0.2}`,
		`{"index":2,"relevance_score":0.3}`
	whole := `{"results":[` + zero + `,` + one + `,` + two + `],"meta":{"billed_units":{"search_units":7}}}`
	seven := embedding.Usage{BilledUnits: 7, BilledUnitsKnown: true}
	for name, c := range map[string]struct {
		body  string
		usage embedding.Usage
	}{
		"repeated index":      {strings.Replace(whole, two, one, 1), seven},
		"negative index":      {strings.Replace(whole, `"index":2`, `"index":-1`, 1), seven},
		"index beyond":        {strings.Replace(whole, `"index":2`, `"index":3`, 1), seven},
		"no index":            {strings.Replace(whole, `"index":0,`, ``, 1), seven},
		"null index":          {strings.Replace(whole, `"index":0`, `"index":null`, 1), seven},
		"no score":            {strings.Replace(whole, `,"relevance_score":0.1`, ``, 1), seven},
		"null score":          {strings.Replace(whole, `:0.1`, `:null`, 1), seven},
		"null result":         {strings.Replace(whole, zero, `null`, 1), seven},
		"fewer than top_n":    {strings.Replace(whole, `,`+two, ``, 1), seven},
		"more than top_n":     {strings.Replace(whole, two, two+`,{"index":3,"relevance_score":0.4}`, 1), seven},
		"another model":       {strings.Replace(whole, `{"results"`, `{"model":"rerank-v3.5","results"`, 1), seven},
		"negative units":      {strings.Replace(whole, `:7}`, `:-7}`, 1), embedding.Usage{}},
		"fractional units":    {strings.Replace(whole, `:7}`, `:0.5}`, 1), embedding.Usage{}},
		"no results":          {`{"meta":{"billed_units":{"search_units":7}}}`, seven},
		"text score":          {strings.Replace(whole, `:0.1`, `:"secret"`, 1), embedding.Usage{}},
		"unknown shape":       {`{"results":{"secret":1}}`, embedding.Usage{}},
		"score out of floats": {strings.Replace(whole, `:0.1`, `:1e999`, 1), embedding.Usage{}},
		"fractional index":    {strings.Replace(whole, `"index":0`, `"index":0.5`, 1), embedding.Usage{}},
		"cut":                 {whole[:len(whole)/2], embedding.Usage{}},
		"cut at the end":      {whole[:len(whole)-1], embedding.Usage{}},
		"null":                {`null`, embedding.Usage{}},
		"not JSON":            {`<html>secret</html>`, embedding.Usage{}},
	} {
		for _, model := range v5Models() {
			t.Run(name+"/"+model, func(t *testing.T) {
				// Arrange
				s := &service{body: c.body}
				ranker := rankerOf(t, s, model, embedding.Limits{})

				// Act
				out, err := ranker.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "question", pages())

				// Assert: the input comes back as it was, with no new score.
				if !errors.Is(err, ragy.ErrProtocol) || s.calls.Load() != 1 ||
					strings.Contains(err.Error(), "secret") ||
					strings.Contains(err.Error(), "json") {
					t.Fatalf("error %v, %d calls", err, s.calls.Load())
				}
				if ids(out.Documents) != "abc" || slices.ContainsFunc(out.Documents.Documents(), ranked) {
					t.Fatalf("a part of the ranking is delivered: %+v", out.Documents.Documents())
				}
				if out.Usage != c.usage {
					t.Fatalf("usage %+v, want %+v", out.Usage, c.usage)
				}
			})
		}
	}
}

func TestForbiddenDocumentIsNotSent(t *testing.T) {
	// Arrange: the index holds documents of two tenants, the reader has one.
	schemaBuilder := filter.NewSchema()
	if _, err := schemaBuilder.String("tenant"); err != nil {
		t.Fatal(err)
	}
	schema, err := schemaBuilder.Build()
	if err != nil {
		t.Fatal(err)
	}
	index, err := lexical.NewBM25Index(
		schema,
		lexical.Config[part]{SearchFields: []string{"content"}},
		lexical.DefaultTokenizer{},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if err = index.Index([]retrieval.Document[part]{
		{ID: "own", Content: "vacation policy", Meta: part{Tenant: "a"}},
		{ID: "foreign", Content: "vacation policy secret", Meta: part{Tenant: "b"}},
	}); err != nil {
		t.Fatal(err)
	}
	s := &service{body: `{"results":[{"index":0,"relevance_score":0.5}]}`}
	ranker := rankerOf(t, s, "rerank-v5.0-fast", embedding.Limits{})
	var revoked atomic.Bool
	read := modelRead(t, &revoked)

	// Act
	found, err := index.Retrieve(t.Context(), retrieval.Query[struct{}]{
		Text: "vacation", Read: read, Options: retrieval.RetrieveOptions{TopK: 10},
	})
	if err != nil {
		t.Fatal(err)
	}
	out, err := ranker.Rerank(t.Context(), read, "vacation", found)

	// Assert
	if err != nil || ids(out) != "own" || strings.Contains(s.last, "secret") ||
		!strings.Contains(s.last, `"documents":["vacation policy"],"top_n":1`) {
		t.Fatalf("%q, %v, request\n%s", ids(out), err, s.last)
	}
	revoked.Store(true)
	if out, err = ranker.Rerank(t.Context(), read, "vacation", found); !access.IsProtectionFailure(err) ||
		!out.IsEmpty() || s.calls.Load() != 1 {
		t.Fatalf("after the revocation %q, %v, %d calls", ids(out), err, s.calls.Load())
	}
}

func TestV5StatusIsOneCallWithUnknownBill(t *testing.T) {
	for _, status := range []int{400, 401, 404, 408, 422, 429, 499, 500, 503} {
		s := &service{
			status: status, header: http.Header{"Retry-After": {"3600"}, "X-Trial": {"spent"}},
			body: `{"message":"secret","meta":{"billed_units":{"search_units":7}}}`,
		}
		c := rankerOf(t, s, "rerank-v5.0-pro", embedding.Limits{Timeout: 5 * time.Second})
		out, err := c.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "question", pages())
		api, typed := errors.AsType[*core.APIError](err)
		if !typed || api.StatusCode != status || api.Header.Get("Retry-After") != "3600" {
			t.Errorf("%d: status or headers are lost: %v", status, err)
		}
		if s.calls.Load() != 1 || out.Usage != (embedding.Usage{}) || ids(out.Documents) != "abc" ||
			strings.Contains(err.Error(), "secret") || errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("%d: %d calls, usage %+v, %v", status, s.calls.Load(), out.Usage, err)
		}
	}
}

func TestV5LimitsAndCancellation(t *testing.T) {
	cancelled, cancel := context.WithCancel(t.Context())
	cancel()
	for name, c := range map[string]struct {
		ctx    context.Context
		limits embedding.Limits
		query  string
		want   error
	}{
		// The query counts as an input too.
		"inputs":      {t.Context(), embedding.Limits{MaxInputs: 3}, "question", ragy.ErrInvalidArgument},
		"input bytes": {t.Context(), embedding.Limits{MaxInputBytes: 20}, "question", ragy.ErrInvalidArgument},
		"request":     {t.Context(), embedding.Limits{MaxRequestBytes: 40}, "question", ragy.ErrInvalidArgument},
		"no query":    {t.Context(), embedding.Limits{}, "  ", ragy.ErrEmptyText},
		"cancelled":   {cancelled, embedding.Limits{}, "question", context.Canceled},
	} {
		t.Run(name, func(t *testing.T) {
			s := &service{body: `{"results":[]}`}
			out, err := rankerOf(t, s, "rerank-v5.0-fast", c.limits).
				RerankWithUsage(c.ctx, retrieval.UnrestrictedRead(), c.query, pages())
			if !errors.Is(err, c.want) || s.calls.Load() != 0 || out.Usage != (embedding.Usage{}) {
				t.Fatalf("%v, %d calls, usage %+v", err, s.calls.Load(), out.Usage)
			}
		})
	}
}

func TestLargeAnswerIsRejectedWithItsBill(t *testing.T) {
	// Arrange: the ranking is whole, only its size is over the limit.
	s := &service{body: `{"results":[{"index":0,"relevance_score":0.1},{"index":1,"relevance_score":0.2},` +
		`{"index":2,"relevance_score":0.3}],"meta":{"billed_units":{"search_units":7}}}`}
	c := rankerOf(t, s, "rerank-v5.0-pro", embedding.Limits{MaxResponseBytes: 64})

	// Act
	out, err := c.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "question", pages())

	// Assert
	if !errors.Is(err, ragy.ErrProtocol) || ids(out.Documents) != "abc" ||
		slices.ContainsFunc(out.Documents.Documents(), ranked) ||
		out.Usage != (embedding.Usage{BilledUnits: 7, BilledUnitsKnown: true}) {
		t.Fatalf("%q, usage %+v, %v", ids(out.Documents), out.Usage, err)
	}
}

func TestRankingKeepsTheResolver(t *testing.T) {
	// Arrange: documents with the same content are one document for this resolver.
	resolver := contracttest.ContentMergeResolver[part]{}
	doc := func(id string) retrieval.Document[part] {
		return retrieval.Document[part]{ID: id, Content: "same text", ScoreState: retrieval.ScorePresent,
			ScoreSemantics: "rerank.model-native"}
	}
	s := &service{body: `{"results":[{"index":0,"relevance_score":0.5}]}`}

	// Act
	out, err := rankerOf(t, s, "rerank-v5.0-fast", embedding.Limits{}).Rerank(t.Context(),
		retrieval.UnrestrictedRead(),
		"question", retrieval.NewResultSet([]retrieval.Document[part]{doc("a")}, resolver))
	if err != nil {
		t.Fatal(err)
	}
	merged, err := out.Merge(retrieval.NewResultSet([]retrieval.Document[part]{doc("b")}, nil))

	// Assert
	if err != nil || merged.Len() != 1 {
		t.Fatalf("%d documents, %v", merged.Len(), err)
	}
}

func TestEveryKnownCounterIsKept(t *testing.T) {
	const ranking = `[{"index":0,"relevance_score":0.1},{"index":1,"relevance_score":0.2},{"index":2,"relevance_score":0.3}]`
	tokens := func(n int64) embedding.Usage { return embedding.Usage{InputTokens: n, InputTokensKnown: true} }
	units := embedding.Usage{BilledUnits: 7, BilledUnitsKnown: true}
	both := embedding.Usage{InputTokens: 192, InputTokensKnown: true, BilledUnits: 7, BilledUnitsKnown: true}
	for name, c := range map[string]struct {
		meta, results string
		want          embedding.Usage
		err           error
	}{
		"billed tokens":              {`{"billed_units":{"input_tokens":192}}`, ranking, tokens(192), nil},
		"no tokens billed":           {`{"billed_units":{"input_tokens":0}}`, ranking, tokens(0), nil},
		"tokens of the model":        {`{"tokens":{"input_tokens":192}}`, ranking, tokens(192), nil},
		"billed before the model":    {`{"billed_units":{"input_tokens":192},"tokens":{"input_tokens":200}}`, ranking, tokens(192), nil},
		"billed zero":                {`{"billed_units":{"input_tokens":0},"tokens":{"input_tokens":200}}`, ranking, tokens(0), nil},
		"tokens and units":           {`{"billed_units":{"input_tokens":192,"search_units":7}}`, ranking, both, nil},
		"neither":                    {`{"billed_units":{}}`, ranking, embedding.Usage{}, nil},
		"rejected ranking":           {`{"billed_units":{"input_tokens":192}}`, `[]`, tokens(192), ragy.ErrProtocol},
		"negative tokens":            {`{"billed_units":{"input_tokens":-1,"search_units":7}}`, ranking, units, ragy.ErrProtocol},
		"fractional tokens":          {`{"billed_units":{"input_tokens":0.5}}`, ranking, embedding.Usage{}, ragy.ErrProtocol},
		"tokens beyond exact floats": {`{"tokens":{"input_tokens":9007199254740992}}`, ranking, embedding.Usage{}, ragy.ErrProtocol},
		"negative units":             {`{"billed_units":{"input_tokens":192,"search_units":-7}}`, ranking, tokens(192), ragy.ErrProtocol},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := &service{body: `{"results":` + c.results + `,"meta":` + c.meta + `}`}
			ranker := rankerOf(t, s, "rerank-v5.0-pro", embedding.Limits{})

			// Act
			out, err := ranker.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "question", pages())

			// Assert
			if !errors.Is(err, c.err) || (c.err != nil && ids(out.Documents) != "abc") || out.Usage != c.want {
				t.Fatalf("%q, usage %+v, want %+v, %v", ids(out.Documents), out.Usage, c.want, err)
			}
		})
	}
}

func TestRankIsTheNewPlace(t *testing.T) {
	// Arrange: the first search has already numbered the documents.
	docs := pages().Documents()
	for i := range docs {
		docs[i].Rank = i + 1
	}
	input := retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[part]{})
	places := func(rs retrieval.ResultSet[part]) []int {
		var out []int
		for _, d := range rs.Documents() {
			out = append(out, d.Rank)
		}
		return out
	}
	s := &service{body: `{"results":[{"index":2,"relevance_score":0.9},` +
		`{"index":1,"relevance_score":0.4},{"index":0,"relevance_score":0}]}`}
	c := rankerOf(t, s, "rerank-v5.0-pro", embedding.Limits{})

	// Act
	out, err := c.Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", input)
	s.body = `{"results":[]}`
	kept, damaged := c.Rerank(t.Context(), retrieval.UnrestrictedRead(), "question", input)

	// Assert: a refused answer changes no place.
	if err != nil || ids(out) != "cba" || !slices.Equal(places(out), []int{1, 2, 3}) {
		t.Fatalf("%q %v, %v", ids(out), places(out), err)
	}
	if !errors.Is(damaged, ragy.ErrProtocol) || ids(kept) != "abc" || !slices.Equal(places(kept), []int{1, 2, 3}) {
		t.Fatalf("%q %v, %v", ids(kept), places(kept), damaged)
	}
}

func TestEqualScoresOfALongList(t *testing.T) {
	// Arrange: a short list would hide an unstable sort.
	const count = 32
	docs := make([]retrieval.Document[part], count)
	results := make([]string, count)
	var even, odd []string
	for i := range docs {
		id := strconv.Itoa(i)
		docs[i] = retrieval.Document[part]{ID: id, Content: "text"}
		results[count-1-i] = `{"index":` + id + `,"relevance_score":0.` + strconv.Itoa(i%2+1) + `}`
		if i%2 == 0 {
			even = append(even, id)
		} else {
			odd = append(odd, id)
		}
	}
	s := &service{body: `{"results":[` + strings.Join(results, ",") + `]}`}

	// Act
	out, err := rankerOf(t, s, "rerank-v5.0-fast", embedding.Limits{}).Rerank(t.Context(),
		retrieval.UnrestrictedRead(), "question", retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[part]{}))

	// Assert
	if err != nil || ids(out) != strings.Join(append(odd, even...), "") {
		t.Fatalf("%q, %v", ids(out), err)
	}
}

// hollow says that it has documents and gives none.
type hollow struct{ retrieval.ResultSet[part] }

func (hollow) Documents() []retrieval.Document[part] { return nil }

func TestWhatComesBackWithoutACall(t *testing.T) {
	with := func(second retrieval.Document[part]) retrieval.ResultSet[part] {
		docs := pages().Documents()
		docs[1] = second
		return retrieval.NewResultSet(docs, retrieval.DocumentIDResolver[part]{})
	}
	noID := with(retrieval.Document[part]{Content: "text"})
	two := retrieval.NewResultSet(
		append(noID.Documents(), retrieval.Document[part]{ID: "d", Content: "text", Rank: -1}),
		retrieval.DocumentIDResolver[part]{},
	)
	var none *hollow
	for name, c := range map[string]struct {
		docs   retrieval.ResultSet[part]
		limits embedding.Limits
		want   error
		ids    string
	}{
		"no ID":                {noID, embedding.Limits{}, ragy.ErrMissingID, "ac"},
		"two invalid":          {two, embedding.Limits{}, ragy.ErrMissingID, "ac"},
		"no ID and over limit": {noID, embedding.Limits{MaxInputs: 2}, ragy.ErrMissingID, "ac"},
		"over limit":           {pages(), embedding.Limits{MaxInputs: 3}, ragy.ErrInvalidArgument, "abc"},
		"too many bytes":       {pages(), embedding.Limits{MaxInputBytes: 41}, ragy.ErrInvalidArgument, "abc"},
		"blank text": {with(retrieval.Document[part]{ID: "b", Content: " \n"}), embedding.Limits{},
			ragy.ErrInvalidArgument, "abc"},
		"not UTF-8": {with(retrieval.Document[part]{ID: "b", Content: "\xff"}), embedding.Limits{},
			ragy.ErrInvalidArgument, "abc"},
		"set without documents": {hollow{pages()}, embedding.Limits{}, nil, ""},
		"typed nil":             {none, embedding.Limits{}, nil, ""},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := &service{body: `{}`}
			client := rankerOf(t, s, v5Models()[0], c.limits)

			// Act
			out, err := client.RerankWithUsage(t.Context(), retrieval.UnrestrictedRead(), "q", c.docs)

			// Assert
			if !errors.Is(err, c.want) || ids(out.Documents) != c.ids || s.calls.Load() != 0 ||
				out.Usage != (embedding.Usage{}) {
				t.Fatalf("%q, %v, %d calls, %+v", ids(out.Documents), err, s.calls.Load(), out.Usage)
			}
		})
	}
}

func TestTextsAreSentAsTheyAre(t *testing.T) {
	// Arrange: 7 bytes of the question and 18 of the text are exactly the limit.
	s := &service{body: `{"results":[{"index":0,"relevance_score":0.5}]}`}
	client := rankerOf(t, s, v5Models()[0], embedding.Limits{MaxInputs: 2, MaxInputBytes: 25})
	docs := retrieval.NewResultSet([]retrieval.Document[part]{{ID: "a", Content: "  text of a note\t "}},
		retrieval.DocumentIDResolver[part]{})

	// Act
	_, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), " what? ", docs)

	// Assert
	if err != nil || !strings.Contains(s.last, `"query":" what? ","documents":["  text of a note\t "]`) {
		t.Fatalf("%v\n%s", err, s.last)
	}
}

// revoking takes the right to read away while the documents are read.
type revoking struct {
	retrieval.ResultSet[part]

	revoked *atomic.Bool
}

func (r revoking) Documents() []retrieval.Document[part] {
	r.revoked.Store(true)
	return r.ResultSet.Documents()
}

func TestRevokedWhileTheTextsArePrepared(t *testing.T) {
	// Arrange
	var revoked atomic.Bool
	s := &service{body: `{}`}
	client := rankerOf(t, s, v5Models()[0], embedding.Limits{})

	// Act
	out, err := client.Rerank(t.Context(), modelRead(t, &revoked), "q", revoking{pages(), &revoked})

	// Assert
	if !access.IsProtectionFailure(err) || !out.IsEmpty() || s.calls.Load() != 0 {
		t.Fatalf("%q, %v, %d calls", ids(out), err, s.calls.Load())
	}
}

func TestStatusIsKeptWhenItsBodyIsCutOff(t *testing.T) {
	for _, status := range []int{400, 401, 403, 404, 422, 429, 500} {
		// Arrange: the server promises 100 bytes and closes the connection earlier.
		s := &service{status: status, header: http.Header{"Content-Length": {"100"}}, body: `{"message":"secret`}
		client := rankerOf(t, s, v5Models()[0], embedding.Limits{})

		// Act
		out, err := client.Rerank(t.Context(), retrieval.UnrestrictedRead(), "q", pages())

		// Assert
		want := ragy.ErrInvalidArgument
		if status == 429 || status == 500 {
			want = ragy.ErrUnavailable
		}
		api, ok := errors.AsType[*core.APIError](err)
		if !errors.Is(err, want) || !ok || api.StatusCode != status || ids(out) != "abc" || s.calls.Load() != 1 ||
			strings.Contains(err.Error(), "secret") {
			t.Errorf("%d: %q, %v, %d calls", status, ids(out), err, s.calls.Load())
		}
	}
}
