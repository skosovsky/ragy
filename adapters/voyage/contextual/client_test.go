package contextual_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/adapters/voyage/contextual"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/source"
)

const (
	key     = "secret-key"
	private = "private text"
)

func space(dimension int) embedding.Space {
	return embedding.Space{
		Model: "voyage-context-4", ModelRevision: "unobserved", Configuration: "chunks/v1",
		VectorSpace: "voyage-context-4", Dimension: dimension, Metric: embedding.Cosine,
	}
}

func chunk(document, access, artifact, text string) contextual.Chunk {
	return contextual.Chunk{Text: text, Reference: source.Reference{
		Namespace: "reports", Source: document, Revision: "r1", Transformation: "rows/v1",
		AccessFingerprint: access, Artifact: artifact, Representation: "text",
	}}
}

// twoReports has groups of three and two chunks. The rows have the same text.
func twoReports() []contextual.Group {
	return []contextual.Group{
		{Chunks: []contextual.Chunk{
			chunk("north", "staff", "head", "North, million EUR"),
			chunk("north", "staff", "row-1", "Revenue 12"), chunk("north", "staff", "row-2", "Costs 7"),
		}},
		{Chunks: []contextual.Chunk{
			chunk("south", "staff", "head", "South, thousand USD"), chunk("south", "staff", "row-1", "Revenue 12"),
		}},
	}
}

type (
	item struct {
		Index     any `json:"index"`
		Embedding any `json:"embedding"`
	}
	group struct {
		Index any    `json:"index"`
		Data  []item `json:"data"`
	}
	reply struct {
		Data  []group        `json:"data"`
		Model any            `json:"model,omitempty"`
		Usage map[string]any `json:"usage,omitempty"`
	}
)

func vector(width, place int) []float32 {
	out := make([]float32, width)
	out[place] = 1
	return out
}

// valid answers in reverse order, so only the indexes restore the hosts order.
func valid(width int, sizes ...int) reply {
	out := reply{Model: "voyage-context-4", Usage: map[string]any{"total_tokens": 21}}
	for g, size := range slices.Backward(sizes) {
		next := group{Index: g}
		for c := range size {
			next.Data = append([]item{{Index: c, Embedding: vector(width, g*10+c)}}, next.Data...)
		}
		out.Data = append(out.Data, next)
	}
	return out
}

type server struct {
	*httptest.Server

	mu     sync.Mutex
	bodies []string
	keys   []string
	paths  []string
}

func (s *server) calls() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.bodies)
}

func serve(t *testing.T, status int, body any) *server {
	t.Helper()
	encoded, isText := body.(string)
	if !isText {
		raw, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		encoded = string(raw)
	}
	s := &server{}
	s.Server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		s.mu.Lock()
		s.bodies, s.keys = append(s.bodies, string(raw)), append(s.keys, r.Header.Get("Authorization"))
		s.paths = append(s.paths, r.Method+" "+r.URL.Path)
		s.mu.Unlock()
		w.Header().Set("Location", "/elsewhere")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, encoded)
	}))
	t.Cleanup(s.Close)
	return s
}

func client(t *testing.T, s *server, change func(*contextual.Config)) *contextual.Client {
	t.Helper()
	cfg := contextual.Config{APIKey: key, BaseURL: s.URL + "/v1", Space: space(256)}
	if change != nil {
		change(&cfg)
	}
	c, err := contextual.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func TestGroupsRequestAndOrder(t *testing.T) {
	// Arrange
	s := serve(t, http.StatusOK, valid(256, 3, 2))
	c := client(t, s, nil)
	groups := twoReports()

	// Act
	result, err := c.EmbedGroups(t.Context(), groups)

	// Assert
	if err != nil || !reflect.DeepEqual(groups, twoReports()) {
		t.Fatal(err)
	}
	var got, want any
	_ = json.Unmarshal([]byte(s.bodies[0]), &got)
	_ = json.Unmarshal(
		[]byte(`{"inputs":[["North, million EUR","Revenue 12","Costs 7"],["South, thousand USD","Revenue 12"]],
		"model":"voyage-context-4","input_type":"document","output_dimension":256,"output_dtype":"float",
		"enable_auto_chunking":false}`),
		&want,
	)
	if !reflect.DeepEqual(got, want) || s.keys[0] != "Bearer "+key || s.calls() != 1 ||
		s.paths[0] != "POST /v1/contextualizedembeddings" {
		t.Fatalf("%s %s", s.paths[0], s.bodies[0])
	}
	if want := (embedding.Usage{InputTokens: 21, InputTokensKnown: true}); result.Usage != want {
		t.Fatalf("%+v", result.Usage)
	}
	for g, group := range groups {
		fingerprint, err := c.Fingerprint(group)
		if err != nil || len(result.Groups) != 2 || result.Groups[g].Fingerprint != fingerprint ||
			len(result.Groups[g].Chunks) != len(group.Chunks) {
			t.Fatalf("group %d: %v", g, err)
		}
		for i, chunk := range group.Chunks {
			embedded := result.Groups[g].Chunks[i]
			if embedded.Reference != chunk.Reference || embedded.Embedding.Space != space(256) ||
				embedded.Embedding.Vector[g*10+i] != 1 {
				t.Errorf("group %d chunk %d: %+v", g, i, embedded.Reference)
			}
		}
	}
}

func TestQueries(t *testing.T) {
	for _, queries := range [][]string{{"revenue"}, {"revenue", "costs", "revenue"}} {
		// Arrange
		s := serve(t, http.StatusOK, valid(1024, slices.Repeat([]int{1}, len(queries))...))
		c := client(t, s, func(cfg *contextual.Config) { cfg.Space = space(1024) })

		// Act
		result, err := c.EmbedQueries(t.Context(), queries)

		// Assert
		if err != nil || len(result.Embeddings) != len(queries) || result.Usage.InputTokens != 21 {
			t.Fatalf("%+v, %v", result.Usage, err)
		}
		var body struct {
			Inputs    [][]string `json:"inputs"`
			Type      string     `json:"input_type"`
			Dimension int        `json:"output_dimension"`
		}
		_ = json.Unmarshal([]byte(s.bodies[0]), &body)
		if body.Type != "query" || body.Dimension != 1024 || len(body.Inputs) != len(queries) {
			t.Fatal(s.bodies[0])
		}
		for i, query := range queries {
			if !slices.Equal(body.Inputs[i], []string{query}) || result.Embeddings[i].Vector[i*10] != 1 {
				t.Errorf("query %d: %q", i, body.Inputs[i])
			}
		}
	}
}

func TestConfig(t *testing.T) {
	good := contextual.Config{APIKey: key, Space: space(2048)}
	if c, err := contextual.New(good); err != nil || c.Space() != space(2048) {
		t.Fatal(err)
	}
	for name, tc := range map[string]struct {
		change func(*contextual.Config)
		want   error
	}{
		"no key":         {func(c *contextual.Config) { c.APIKey = " " }, ragy.ErrInvalidArgument},
		"key with break": {func(c *contextual.Config) { c.APIKey = "a\nb" }, ragy.ErrInvalidArgument},
		"older model":    {func(c *contextual.Config) { c.Space.Model = "voyage-context-3" }, ragy.ErrUnsupported},
		"plain model":    {func(c *contextual.Config) { c.Space.Model = "voyage-4" }, ragy.ErrUnsupported},
		"width":          {func(c *contextual.Config) { c.Space.Dimension = 768 }, ragy.ErrUnsupported},
		"no width":       {func(c *contextual.Config) { c.Space.Dimension = 0 }, ragy.ErrInvalidArgument},
		"negative width": {func(c *contextual.Config) { c.Space.Dimension = -1 }, ragy.ErrInvalidArgument},
		"metric":         {func(c *contextual.Config) { c.Space.Metric = "other" }, ragy.ErrUnsupported},
		"no revision":    {func(c *contextual.Config) { c.Space.ModelRevision = "" }, ragy.ErrInvalidArgument},
		"query in base":  {func(c *contextual.Config) { c.BaseURL = "https://host/v1?a=b" }, ragy.ErrInvalidArgument},
		"limits":         {func(c *contextual.Config) { c.Limits.MaxInputs = -1 }, ragy.ErrInvalidArgument},
	} {
		// Arrange
		cfg := good
		tc.change(&cfg)
		// Act
		c, err := contextual.New(cfg)
		// Assert
		if c != nil || !errors.Is(err, tc.want) || strings.Contains(err.Error(), key) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// An ordinary dense call must not become a contextual one by accident.
func TestClientIsNotADenseEmbedder(t *testing.T) {
	// Arrange
	var c any = client(t, serve(t, http.StatusOK, "{}"), nil)
	// Act
	_, ok := c.(dense.Embedder)
	// Assert
	if ok {
		t.Fatal("the client is a dense embedder")
	}
}

func TestGroupsRefusedBeforeTheRequest(t *testing.T) {
	many := func(groups, chunks int) []contextual.Group {
		out := make([]contextual.Group, groups)
		for g := range out {
			for c := range chunks {
				out[g].Chunks = append(out[g].Chunks, chunk(strconv.Itoa(g), "staff", strconv.Itoa(c), "x"))
			}
		}
		return out
	}
	broken := errors.New("tokenizer")
	for name, tc := range map[string]struct {
		groups func([]contextual.Group) []contextual.Group
		config func(*contextual.Config)
		want   error
	}{
		"nothing":     {groups: func([]contextual.Group) []contextual.Group { return nil }},
		"empty group": {groups: func(g []contextual.Group) []contextual.Group { return append(g, contextual.Group{}) }},
		"blank text":  {groups: func(g []contextual.Group) []contextual.Group { g[0].Chunks[1].Text = " \n"; return g }},
		"broken text": {groups: func(g []contextual.Group) []contextual.Group { g[0].Chunks[1].Text = "\xff"; return g }},
		"no reference": {groups: func(g []contextual.Group) []contextual.Group {
			g[0].Chunks[1].Reference = source.Reference{}
			return g
		}},
		"no representation": {groups: func(g []contextual.Group) []contextual.Group {
			for i := range g[0].Chunks {
				g[0].Chunks[i].Reference.Representation = ""
			}
			return g
		}},
		"another document": {groups: func(g []contextual.Group) []contextual.Group {
			g[0].Chunks[1].Reference.Source = "west"
			return g
		}},
		"another namespace": {groups: func(g []contextual.Group) []contextual.Group {
			g[0].Chunks[1].Reference.Namespace = "other"
			return g
		}},
		"another access": {groups: func(g []contextual.Group) []contextual.Group {
			g[0].Chunks[2].Reference.AccessFingerprint = "board"
			return g
		}},
		"another revision": {groups: func(g []contextual.Group) []contextual.Group {
			g[0].Chunks[2].Reference.Revision = "r2"
			return g
		}},
		"another division": {groups: func(g []contextual.Group) []contextual.Group {
			g[0].Chunks[2].Reference.Transformation = "rows/v2"
			return g
		}},
		"repeated chunk": {groups: func(g []contextual.Group) []contextual.Group {
			g[0].Chunks[2].Reference.Artifact = "row-1"
			return g
		}},
		"divided document": {groups: func(g []contextual.Group) []contextual.Group {
			return []contextual.Group{{Chunks: g[0].Chunks[:2]}, {Chunks: g[0].Chunks[2:]}}
		}},
		"two revisions": {groups: func(g []contextual.Group) []contextual.Group {
			other := chunk("north", "staff", "head", "North")
			other.Reference.Revision = "r2"
			return append(g, contextual.Group{Chunks: []contextual.Chunk{other}})
		}},
		"local count": {config: func(c *contextual.Config) { c.Limits.MaxInputs = 4 }},
		"local bytes": {config: func(c *contextual.Config) { c.Limits.MaxInputBytes = 20 }},
		"local body":  {config: func(c *contextual.Config) { c.Limits.MaxRequestBytes = 50 }},
		"1001 groups": {
			groups: func([]contextual.Group) []contextual.Group { return many(1001, 1) },
			config: func(c *contextual.Config) { c.Limits.MaxInputs = 1 << 20 },
		},
		"16001 chunks": {
			groups: func([]contextual.Group) []contextual.Group { return many(1, 16001) },
			config: func(c *contextual.Config) { c.Limits.MaxInputs = 1 << 20 },
		},
		"tokens": {config: func(c *contextual.Config) {
			c.CountTokens = func(string) (int, error) { return 6401, nil }
		}},
		"negative tokens": {config: func(c *contextual.Config) {
			c.CountTokens = func(string) (int, error) { return -1, nil }
		}},
		"huge tokens": {config: func(c *contextual.Config) {
			c.CountTokens = func(string) (int, error) { return int(^uint(0) >> 1), nil }
		}},
		"tokenizer": {
			config: func(c *contextual.Config) { c.CountTokens = func(string) (int, error) { return 0, broken } },
			want:   broken,
		},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := serve(t, http.StatusOK, valid(256, 3, 2))
			c := client(t, s, tc.config)
			groups := twoReports()
			if tc.groups != nil {
				groups = tc.groups(groups)
			}
			if tc.want == nil {
				tc.want = ragy.ErrInvalidArgument
			}

			// Act
			result, err := c.EmbedGroups(t.Context(), groups)

			// Assert
			if !errors.Is(err, tc.want) || s.calls() != 0 || !reflect.DeepEqual(result, contextual.Result{}) {
				t.Fatalf("%v, %d calls", err, s.calls())
			}
		})
	}
}

func TestQueriesRefusedBeforeTheRequest(t *testing.T) {
	for name, queries := range map[string][]string{
		"nothing": nil, "blank": {"a", ""}, "broken": {"\xff"}, "1001": slices.Repeat([]string{"x"}, 1001),
		"tokens": slices.Repeat([]string{"x"}, 33),
	} {
		// Arrange
		s := serve(t, http.StatusOK, valid(256, 1))
		c := client(t, s, func(cfg *contextual.Config) {
			cfg.Limits.MaxInputs = 1 << 20
			cfg.CountTokens = func(string) (int, error) { return 1000, nil }
			if name == "1001" {
				cfg.CountTokens = nil
			}
		})
		// Act
		result, err := c.EmbedQueries(t.Context(), queries)
		// Assert
		if !errors.Is(err, ragy.ErrInvalidArgument) || s.calls() != 0 || len(result.Embeddings) != 0 {
			t.Errorf("%s: %v, %d calls", name, err, s.calls())
		}
	}
}

func TestLimitsAreInclusive(t *testing.T) {
	// Arrange
	s := serve(t, http.StatusOK, valid(256, 3, 2))
	c := client(t, s, func(cfg *contextual.Config) {
		cfg.Limits.MaxInputs = 5
		cfg.CountTokens = func(string) (int, error) { return 6400, nil }
	})
	// Act
	_, err := c.EmbedGroups(t.Context(), twoReports())
	// Assert
	if err != nil || s.calls() != 1 {
		t.Fatal(err)
	}
}

func TestProviderLimitsAreInclusive(t *testing.T) {
	for _, sizes := range [][]int{slices.Repeat([]int{1}, 1000), {16000}} {
		// Arrange
		groups := make([]contextual.Group, len(sizes))
		for g, size := range sizes {
			for i := range size {
				groups[g].Chunks = append(groups[g].Chunks, chunk(strconv.Itoa(g), "staff", strconv.Itoa(i), "x"))
			}
		}
		s := serve(t, http.StatusBadRequest, "")
		c := client(t, s, func(cfg *contextual.Config) { cfg.Limits.MaxInputs = 1 << 20 })
		// Act
		_, err := c.EmbedGroups(t.Context(), groups)
		// Assert: the request has been sent.
		if err == nil || s.calls() != 1 {
			t.Error(len(sizes), err)
		}
	}
}

func TestDefaultAddress(t *testing.T) {
	// Arrange
	var address string
	c, err := contextual.New(contextual.Config{
		APIKey: key, Space: space(256), HTTPClient: doer(func(r *http.Request) (*http.Response, error) {
			address = r.URL.String()
			return nil, errors.New("offline")
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	// Act
	_, err = c.EmbedQueries(t.Context(), []string{"revenue"})
	// Assert
	if err == nil || address != "https://api.voyageai.com/v1/contextualizedembeddings" {
		t.Fatal(address, err)
	}
}

// One document may have a context for every access scope.
func TestScopesOfOneDocument(t *testing.T) {
	// Arrange: another namespace is another document, and one group may mix representations.
	foreign, table := chunk("north", "staff", "head", "North"), chunk("north", "staff", "row", "Revenue 12")
	foreign.Reference.Namespace, table.Reference.Representation = "other", "table"
	s := serve(t, http.StatusOK, valid(256, 2, 1, 1))
	// Act
	_, err := client(t, s, nil).EmbedGroups(t.Context(), []contextual.Group{
		{Chunks: []contextual.Chunk{chunk("north", "staff", "head", "North"), table}},
		{Chunks: []contextual.Chunk{chunk("north", "board", "head", "North")}},
		{Chunks: []contextual.Chunk{foreign}},
	})
	// Assert
	if err != nil {
		t.Fatal(err)
	}
}

func TestDamagedAnswer(t *testing.T) {
	for name, change := range map[string]func(*reply){
		"lost group":        func(r *reply) { r.Data = r.Data[:1] },
		"extra group":       func(r *reply) { r.Data = append(r.Data, group{Index: 2}) },
		"lost chunk":        func(r *reply) { r.Data[0].Data = r.Data[0].Data[:1] },
		"extra chunk":       func(r *reply) { r.Data[0].Data = append(r.Data[0].Data, item{2, vector(256, 0)}) },
		"exchanged groups":  func(r *reply) { r.Data[0].Index, r.Data[1].Index = 0, 1 },
		"repeated group":    func(r *reply) { r.Data[0] = r.Data[1] },
		"repeated chunk":    func(r *reply) { r.Data[0].Data[0].Index = 0 },
		"foreign group":     func(r *reply) { r.Data[0].Index = 2 },
		"negative group":    func(r *reply) { r.Data[0].Index = -1 },
		"foreign chunk":     func(r *reply) { r.Data[0].Data[0].Index = 2 },
		"negative chunk":    func(r *reply) { r.Data[0].Data[0].Index = -1 },
		"null group index":  func(r *reply) { r.Data[1].Index = nil },
		"null chunk index":  func(r *reply) { r.Data[1].Data[0].Index = nil },
		"fractional index":  func(r *reply) { r.Data[0].Index = 0.5 },
		"text index":        func(r *reply) { r.Data[0].Data[0].Index = "1" },
		"null vector":       func(r *reply) { r.Data[0].Data[0].Embedding = nil },
		"null number":       func(r *reply) { r.Data[0].Data[0].Embedding = append(make([]any, 1), slices.Repeat([]any{1}, 255)...) },
		"text number":       func(r *reply) { r.Data[0].Data[0].Embedding = slices.Repeat([]any{"1"}, 256) },
		"base64":            func(r *reply) { r.Data[0].Data[0].Embedding = "AAAA" },
		"narrow vector":     func(r *reply) { r.Data[0].Data[0].Embedding = vector(255, 0) },
		"wide vector":       func(r *reply) { r.Data[0].Data[0].Embedding = vector(1024, 0) },
		"zero vector":       func(r *reply) { r.Data[0].Data[0].Embedding = make([]float32, 256) },
		"overflow":          func(r *reply) { r.Data[0].Data[0].Embedding = slices.Repeat([]any{1e300}, 256) },
		"another model":     func(r *reply) { r.Model = "voyage-context-3" },
		"model is a number": func(r *reply) { r.Model = 4 },
		"no data":           func(r *reply) { r.Data = nil },
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			answer := valid(256, 3, 2)
			change(&answer)
			c := client(t, serve(t, http.StatusOK, answer), nil)

			// Act
			result, err := c.EmbedGroups(t.Context(), twoReports())

			// Assert: the vectors are gone and the paid tokens are not.
			want := contextual.Result{Usage: embedding.Usage{InputTokens: 21, InputTokensKnown: true}}
			if !errors.Is(err, ragy.ErrProtocol) || !reflect.DeepEqual(result, want) {
				t.Fatalf("%v, %+v", err, result.Usage)
			}
		})
	}
}

func TestDamagedAnswerForQueries(t *testing.T) {
	// Arrange
	c := client(t, serve(t, http.StatusOK, valid(256, 1)), nil)
	// Act
	result, err := c.EmbedQueries(t.Context(), []string{"revenue", "costs"})
	// Assert
	want := dense.Result{Usage: embedding.Usage{InputTokens: 21, InputTokensKnown: true}}
	if !errors.Is(err, ragy.ErrProtocol) || !reflect.DeepEqual(result, want) {
		t.Fatalf("%v, %+v", err, result.Usage)
	}
}

func TestUsage(t *testing.T) {
	for name, tc := range map[string]struct {
		usage map[string]any
		want  embedding.Usage
		err   error
	}{
		"absent":   {},
		"null":     {usage: map[string]any{"total_tokens": nil}},
		"zero":     {usage: map[string]any{"total_tokens": 0}, want: embedding.Usage{InputTokensKnown: true}},
		"negative": {usage: map[string]any{"total_tokens": -1}, err: ragy.ErrProtocol},
		"text":     {usage: map[string]any{"total_tokens": "21"}, err: ragy.ErrProtocol},
	} {
		// Arrange
		answer := valid(256, 3, 2)
		answer.Usage = tc.usage
		// Act
		result, err := client(t, serve(t, http.StatusOK, answer), nil).EmbedGroups(t.Context(), twoReports())
		// Assert
		if !errors.Is(err, tc.err) || result.Usage != tc.want || (len(result.Groups) == 2) != (tc.err == nil) {
			t.Errorf("%s: %+v, %v", name, result.Usage, err)
		}
	}
}

func TestStatusesAndBodies(t *testing.T) {
	whole, _ := json.Marshal(valid(256, 3, 2))
	for name, tc := range map[string]struct {
		status int
		body   string
		limit  int64
		want   error
	}{
		"redirect":    {status: http.StatusTemporaryRedirect, want: ragy.ErrProtocol},
		"bad request": {status: http.StatusBadRequest, body: `{"detail":"` + private + `"}`, want: ragy.ErrInvalidArgument},
		"key":         {status: http.StatusUnauthorized, body: key},
		"rate":        {status: http.StatusTooManyRequests},
		"server":      {status: http.StatusBadGateway, body: private, want: ragy.ErrUnavailable},
		"cut":         {status: http.StatusOK, body: string(whole[:len(whole)-9]), want: ragy.ErrProtocol},
		"two values":  {status: http.StatusOK, body: string(whole) + "{}", want: ragy.ErrProtocol},
		"empty":       {status: http.StatusOK, want: ragy.ErrProtocol},
		"array":       {status: http.StatusOK, body: "[]", want: ragy.ErrProtocol},
		"large":       {status: http.StatusOK, body: string(whole), limit: int64(len(whole) - 1), want: ragy.ErrProtocol},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := serve(t, tc.status, tc.body)
			c := client(t, s, func(cfg *contextual.Config) { cfg.Limits.MaxResponseBytes = tc.limit })
			groups := twoReports()
			groups[0].Chunks[0].Text = private

			// Act
			result, err := c.EmbedGroups(t.Context(), groups)

			// Assert: one call, no text and no key in the error.
			if err == nil || tc.want != nil && !errors.Is(err, tc.want) || s.calls() != 1 ||
				!reflect.DeepEqual(result, contextual.Result{}) ||
				strings.Contains(err.Error(), private) || strings.Contains(err.Error(), key) {
				t.Fatalf("%v, %d calls", err, s.calls())
			}
		})
	}
}

func TestBrokenLocation(t *testing.T) {
	// Arrange
	calls := 0
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.Header().Set("Location", "http://%zz")
		w.WriteHeader(http.StatusFound)
	}))
	defer s.Close()
	c, err := contextual.New(contextual.Config{APIKey: key, BaseURL: s.URL, Space: space(256)})
	if err != nil {
		t.Fatal(err)
	}
	// Act
	_, err = c.EmbedGroups(t.Context(), twoReports())
	// Assert
	if !errors.Is(err, ragy.ErrUnavailable) || calls != 1 || strings.Contains(err.Error(), "%zz") {
		t.Fatal(err, calls)
	}
}

type doer func(*http.Request) (*http.Response, error)

func (d doer) Do(r *http.Request) (*http.Response, error) { return d(r) }

func TestCancellationAndDeadline(t *testing.T) {
	whole, _ := json.Marshal(valid(256, 3, 2))
	answer := func(body io.Reader) *http.Response {
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(body)}
	}
	for name, tc := range map[string]struct {
		exchange func(context.CancelFunc, *http.Request) (*http.Response, error)
		before   bool
		timeout  time.Duration
		want     error
		known    bool
	}{
		"before": {before: true, want: context.Canceled},
		"during": {want: context.Canceled, exchange: func(cancel context.CancelFunc, r *http.Request) (*http.Response, error) {
			cancel()
			<-r.Context().Done()
			return nil, errors.New(private)
		}},
		"own timeout": {want: context.DeadlineExceeded, timeout: 50 * time.Millisecond, exchange: func(_ context.CancelFunc, r *http.Request) (*http.Response, error) {
			<-r.Context().Done()
			return nil, r.Context().Err()
		}},
		"at the end of the body": {want: context.Canceled, exchange: func(cancel context.CancelFunc, _ *http.Request) (*http.Response, error) {
			return answer(&lastRead{Reader: strings.NewReader(string(whole)), last: cancel}), nil
		}},
		"after the whole answer": {want: context.Canceled, known: true, exchange: func(cancel context.CancelFunc, _ *http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusOK, Body: closing{strings.NewReader(string(whole)), cancel}}, nil
		}},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			calls := 0
			c, err := contextual.New(contextual.Config{
				APIKey: key,
				Space:  space(256),
				Limits: embedding.Limits{Timeout: tc.timeout},
				HTTPClient: doer(
					func(r *http.Request) (*http.Response, error) { calls++; return tc.exchange(cancel, r) },
				),
			})
			if err != nil {
				t.Fatal(err)
			}
			if tc.before {
				cancel()
			}

			// Act
			result, err := c.EmbedGroups(ctx, twoReports())

			// Assert
			if !errors.Is(err, tc.want) || len(result.Groups) != 0 || result.Usage.InputTokensKnown != tc.known ||
				calls != map[bool]int{false: 1}[tc.before] ||
				strings.Contains(err.Error(), private) {
				t.Fatalf("%v, %d calls", err, calls)
			}
		})
	}
}

type closing struct {
	io.Reader

	last func()
}

func (c closing) Close() error { c.last(); return nil }

type lastRead struct {
	io.Reader

	last func()
}

func (r *lastRead) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if err != nil {
		r.last()
	}
	return n, err
}

func TestTimeoutOfTheHostClient(t *testing.T) {
	// Arrange
	release := make(chan struct{})
	s := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { <-release }))
	defer s.Close()
	defer close(release)
	c, err := contextual.New(contextual.Config{
		APIKey: key, BaseURL: s.URL, Space: space(256), HTTPClient: &http.Client{Timeout: 50 * time.Millisecond},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Act
	_, err = c.EmbedGroups(t.Context(), twoReports())
	// Assert
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatal(err)
	}
}

func TestCancellationWhileCounting(t *testing.T) {
	// Arrange
	s := serve(t, http.StatusOK, valid(256, 3, 2))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	counted := 0
	c := client(t, s, func(cfg *contextual.Config) {
		cfg.CountTokens = func(string) (int, error) { counted++; cancel(); return 0, errors.New(private) }
	})
	// Act
	_, err := c.EmbedGroups(ctx, twoReports())
	// Assert
	if !errors.Is(err, context.Canceled) || s.calls() != 0 || counted != 1 {
		t.Fatal(err, counted)
	}
}

func TestFingerprint(t *testing.T) {
	// Arrange
	c := client(t, serve(t, http.StatusOK, "{}"), nil)
	wide := client(t, serve(t, http.StatusOK, "{}"), func(cfg *contextual.Config) { cfg.Space = space(512) })
	base, err := c.Fingerprint(twoReports()[0])
	if err != nil || base == "" {
		t.Fatal(err)
	}
	seen := map[string]string{base: "base"}
	for name, change := range map[string]func(contextual.Group) contextual.Group{
		"neighbour text": func(g contextual.Group) contextual.Group { g.Chunks[0].Text += "."; return g },
		"order":          func(g contextual.Group) contextual.Group { slices.Reverse(g.Chunks); return g },
		"lost neighbour": func(g contextual.Group) contextual.Group { g.Chunks = g.Chunks[:2]; return g },
		"artifact":       func(g contextual.Group) contextual.Group { g.Chunks[1].Reference.Artifact = "x"; return g },
		"moved boundary": func(g contextual.Group) contextual.Group {
			g.Chunks[0].Text, g.Chunks[1].Text = g.Chunks[0].Text+"R", g.Chunks[1].Text[1:]
			return g
		},
		"access": func(g contextual.Group) contextual.Group {
			for i := range g.Chunks {
				g.Chunks[i].Reference.AccessFingerprint = "board"
			}
			return g
		},
	} {
		// Act
		changed, changeErr := c.Fingerprint(change(twoReports()[0]))
		// Assert
		if other, repeated := seen[changed]; changeErr != nil || repeated {
			t.Errorf("%s is the same as %s: %v", name, other, changeErr)
		}
		seen[changed] = name
	}
	if again, _ := c.Fingerprint(twoReports()[0]); again != base {
		t.Error("the fingerprint is not stable")
	}
	if other, _ := wide.Fingerprint(twoReports()[0]); slices.Contains(slices.Collect(maps.Keys(seen)), other) {
		t.Error("the fingerprint does not depend on the space")
	}
	for name, group := range map[string]contextual.Group{
		"empty":       {},
		"blank text":  {Chunks: []contextual.Chunk{chunk("north", "staff", "head", " ")}},
		"broken text": {Chunks: []contextual.Chunk{chunk("north", "staff", "head", "\xff")}},
	} {
		if refused, refusedErr := c.Fingerprint(
			group,
		); refused != "" ||
			!errors.Is(refusedErr, ragy.ErrInvalidArgument) {
			t.Errorf("%s: %v", name, refusedErr)
		}
	}
}

func TestZeroClient(t *testing.T) {
	// Arrange
	for _, c := range []*contextual.Client{nil, {}} {
		// Act
		_, groups := c.EmbedGroups(t.Context(), twoReports())
		_, queries := c.EmbedQueries(t.Context(), []string{"a"})
		_, prints := c.Fingerprint(twoReports()[0])
		// Assert
		if !errors.Is(prints, ragy.ErrInvalidArgument) {
			t.Fatal(prints)
		}
		if !errors.Is(groups, ragy.ErrInvalidArgument) || !errors.Is(queries, ragy.ErrInvalidArgument) {
			t.Fatal(groups, queries)
		}
	}
}

func TestConcurrentCalls(t *testing.T) {
	// Arrange
	c := client(t, serve(t, http.StatusOK, valid(256, 3, 2)), nil)
	var wait sync.WaitGroup
	for range 8 {
		wait.Go(func() {
			// Act / Assert
			if _, err := c.EmbedGroups(t.Context(), twoReports()); err != nil {
				t.Error(err)
			}
		})
	}
	wait.Wait()
}
