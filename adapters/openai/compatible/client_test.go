package compatible_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/adapters/openai/compatible"
	"github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

// Protocol checked 2026-12-24 against text-embeddings-inference v1.10.1, docs/openapi.json.
// These fixtures do not attest a running server.
const two = `{"object":"list","data":[{"object":"embedding","index":1,"embedding":[0,1]},` +
	`{"object":"embedding","index":0,"embedding":[1,0]}],"model":"team/любая-модель",` +
	`"usage":{"prompt_tokens":7,"total_tokens":7}}`

// server answers every call with one status and body and keeps the last request.
type server struct {
	status int
	header http.Header
	body   string
	delay  time.Duration
	calls  atomic.Int64
	path   string
	sent   http.Header
	last   string
}

func (s *server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.calls.Add(1)
	body, _ := io.ReadAll(r.Body)
	s.path, s.sent, s.last = r.Method+" "+r.URL.String(), r.Header.Clone(), strings.TrimSpace(string(body))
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

func space() embedding.Space {
	return embedding.Space{Model: "team/любая-модель", ModelRevision: "r1", Configuration: "prefixes-1",
		VectorSpace: "manuals", Dimension: 2, Metric: embedding.Cosine}
}

func start(t *testing.T, s *server, change func(*compatible.Config)) *compatible.Client {
	t.Helper()
	host := httptest.NewServer(s)
	t.Cleanup(host.Close)
	cfg := compatible.Config{BaseURL: host.URL + "/v1", Space: space()}
	if change != nil {
		change(&cfg)
	}
	c, err := compatible.New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

func texts(purpose embedding.Purpose, inputs ...string) dense.Request {
	return dense.Request{Inputs: inputs, Purpose: purpose}
}

func vectors(r dense.Result) string {
	var out []string
	for _, e := range r.Embeddings {
		out = append(out, fmt.Sprint(e.Vector))
	}
	return strings.Join(out, " ")
}

func sameJSON(t *testing.T, a, b string) bool {
	t.Helper()
	var left, right any
	if err := errors.Join(json.Unmarshal([]byte(a), &left), json.Unmarshal([]byte(b), &right)); err != nil {
		t.Fatal(err)
	}
	return reflect.DeepEqual(left, right)
}

func TestRequestBody(t *testing.T) {
	const one = `{"data":[{"index":0,"embedding":[1,0]}]}`
	const head, tail = `{"input":[`, `],"model":"team/любая-модель"`
	prefixes := func(c *compatible.Config) { c.QueryPrefix, c.DocumentPrefix = "query: ", "passage: " }
	for name, c := range map[string]struct {
		change  func(*compatible.Config)
		request dense.Request
		answer  string
		want    string
	}{
		"one text":       {nil, texts(embedding.Document, "a"), one, head + `"a"` + tail + `}`},
		"several texts":  {nil, texts(embedding.Document, "a", "b"), two, head + `"a","b"` + tail + `}`},
		"similarity":     {nil, texts(embedding.Similarity, "a"), one, head + `"a"` + tail + `}`},
		"query rule":     {prefixes, texts(embedding.Query, "a"), one, head + `"query: a"` + tail + `}`},
		"document rule":  {prefixes, texts(embedding.Document, "a"), one, head + `"passage: a"` + tail + `}`},
		"with dimension": {func(c *compatible.Config) { c.SendDimensions = true }, texts(embedding.Query, "a"), one, head + `"a"` + tail + `,"dimensions":2}`},
		"slash at the end": {func(c *compatible.Config) { c.BaseURL += "/" }, texts(embedding.Query, "a"), one,
			head + `"a"` + tail + `}`},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := &server{body: c.answer}
			client := start(t, s, c.change)
			inputs := slices.Clone(c.request.Inputs)

			// Act
			out, err := client.Embed(t.Context(), c.request)

			// Assert
			if err != nil || len(out.Embeddings) != len(inputs) || out.Embeddings[0].Space != space() {
				t.Fatalf("%+v, %v", out, err)
			}
			if s.path != "POST /v1/embeddings" || !sameJSON(t, s.last, c.want) || s.calls.Load() != 1 {
				t.Fatalf("%d calls, %s\n%s\nwant\n%s", s.calls.Load(), s.path, s.last, c.want)
			}
			if !slices.Equal(inputs, c.request.Inputs) {
				t.Fatalf("the request of the host is changed: %q", c.request.Inputs)
			}
		})
	}
}

func TestOrderAndUsage(t *testing.T) {
	for name, c := range map[string]struct {
		usage string
		want  embedding.Usage
	}{
		"known":        {`,"usage":{"prompt_tokens":7,"total_tokens":7}`, embedding.Usage{InputTokens: 7, InputTokensKnown: true}},
		"zero":         {`,"usage":{"prompt_tokens":0,"total_tokens":0}`, embedding.Usage{InputTokensKnown: true}},
		"no usage":     {``, embedding.Usage{}},
		"empty usage":  {`,"usage":{}`, embedding.Usage{}},
		"null usage":   {`,"usage":null`, embedding.Usage{}},
		"no own model": {`,"usage":{"prompt_tokens":1}`, embedding.Usage{InputTokens: 1, InputTokensKnown: true}},
	} {
		// Arrange
		s := &server{body: `{"data":[{"index":1,"embedding":[0,1]},{"index":0,"embedding":[1,0]}]` + c.usage + `}`}

		// Act
		out, err := start(t, s, nil).Embed(t.Context(), texts(embedding.Document, "a", "b"))

		// Assert
		if err != nil || vectors(out) != "[1 0] [0 1]" || out.Usage != c.want {
			t.Errorf("%s: %q, usage %+v, %v", name, vectors(out), out.Usage, err)
		}
	}
}

func TestDamagedAnswerGivesNoVectors(t *testing.T) {
	seven := embedding.Usage{InputTokens: 7, InputTokensKnown: true}
	replaced := func(old, value string) string {
		if strings.Count(two, old) != 1 {
			t.Fatalf("%q is not unique", old)
		}
		return strings.Replace(two, old, value, 1)
	}
	for name, c := range map[string]struct {
		body  string
		usage embedding.Usage
	}{
		"repeated index":   {replaced(`"index":1`, `"index":0`), seven},
		"no index":         {replaced(`"index":1,`, ``), seven},
		"null index":       {replaced(`"index":1`, `"index":null`), seven},
		"negative index":   {replaced(`"index":1`, `"index":-1`), seven},
		"index beyond":     {replaced(`"index":1`, `"index":2`), seven},
		"fractional index": {replaced(`"index":1`, `"index":1.5`), seven},
		"index 1.0":        {replaced(`"index":1`, `"index":1.0`), seven},
		"index 1e0":        {replaced(`"index":1`, `"index":1e0`), seven},
		"text index":       {replaced(`"index":1`, `"index":"1"`), seven},
		"short vector":     {replaced(`[0,1]`, `[1]`), seven},
		"long vector":      {replaced(`[0,1]`, `[0,1,0]`), seven},
		"empty vector":     {replaced(`[0,1]`, `[]`), seven},
		"null vector":      {replaced(`[0,1]`, `null`), seven},
		"null number":      {replaced(`[0,1]`, `[null,1]`), seven},
		"text number":      {replaced(`[0,1]`, `["0",1]`), seven},
		"base64":           {replaced(`[0,1]`, `"AAAAAAAAgD8="`), seven},
		"beyond float32":   {replaced(`[0,1]`, `[1e39,1]`), seven},
		"another model":    {replaced(`team/любая-модель`, `other`), seven},
		"null model":       {replaced(`"team/любая-модель"`, `null`), seven},
		"number as model":  {replaced(`"team/любая-модель"`, `5`), seven},
		"usage list":       {replaced(`{"prompt_tokens":7,"total_tokens":7}`, `[7]`), embedding.Usage{}},
		"usage text":       {replaced(`{"prompt_tokens":7,"total_tokens":7}`, `"7"`), embedding.Usage{}},
		"usage number":     {replaced(`{"prompt_tokens":7,"total_tokens":7}`, `7`), embedding.Usage{}},
		"fewer":            {`{"data":[{"index":0,"embedding":[1,0]}],"usage":{"prompt_tokens":7}}`, seven},
		"no data":          {`{"usage":{"prompt_tokens":7}}`, seven},
		"negative usage":   {replaced(`"prompt_tokens":7`, `"prompt_tokens":-7`), embedding.Usage{}},
		"null":             {`null`, embedding.Usage{}},
		"cut":              {two[:len(two)/2], embedding.Usage{}},
		"not JSON":         {`<html>secret</html>`, embedding.Usage{}},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			s := &server{body: c.body}

			// Act
			out, err := start(t, s, nil).Embed(t.Context(), texts(embedding.Document, "a", "b"))

			// Assert
			if err == nil || out.Embeddings != nil || s.calls.Load() != 1 || strings.Contains(err.Error(), "secret") {
				t.Fatalf("%+v, %v, %d calls", out, err, s.calls.Load())
			}
			if out.Usage != c.usage {
				t.Fatalf("usage %+v, want %+v", out.Usage, c.usage)
			}
		})
	}
}

// A whole answer under another status is not an answer of this endpoint.
func TestOnlyStatus200IsAnAnswer(t *testing.T) {
	for _, status := range []int{201, 202, 203, 206, 300, 301, 302, 303, 304, 307, 308, 400, 500} {
		// Arrange
		s := &server{status: status, body: two, header: http.Header{"Location": {"/v1/embeddings/"}}}

		// Act
		out, err := start(t, s, nil).Embed(t.Context(), texts(embedding.Document, "a", "b"))

		// Assert
		received := status < 400 && status != http.StatusNotModified // The other answers have no usage.
		if err == nil || out.Embeddings != nil || out.Usage.InputTokensKnown != received || s.calls.Load() != 1 {
			t.Errorf("%d: %+v, %v, %d calls", status, out, err, s.calls.Load())
		}
	}
}

// lastByte cancels the call when the whole answer is read and nothing is checked yet.
type lastByte struct {
	io.Reader

	cancel context.CancelFunc
}

func (b lastByte) Read(p []byte) (int, error) {
	n, err := b.Reader.Read(p)
	if err != nil {
		b.cancel()
	}
	return n, err
}

func (lastByte) Close() error { return nil }

type answeringTransport func(*http.Request) *http.Response

func (f answeringTransport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r), nil }

func TestCancellationWithTheAnswer(t *testing.T) {
	for _, c := range []struct {
		status int
		body   string
		tokens int64
	}{{200, two, 7}, {201, two, 7}, {302, two, 7}, {200, `null`, 0}, {302, `null`, 0}} {
		// Arrange
		ctx, cancel := context.WithCancel(t.Context())
		client := start(t, &server{}, func(cfg *compatible.Config) {
			cfg.HTTPClient = &http.Client{Transport: answeringTransport(func(r *http.Request) *http.Response {
				return &http.Response{StatusCode: c.status, Header: http.Header{"Content-Type": {"application/json"}},
					Body: lastByte{strings.NewReader(c.body), cancel}, Request: r}
			})}
		})

		// Act
		out, err := client.Embed(ctx, texts(embedding.Document, "a", "b"))
		cancel()

		// Assert
		if !errors.Is(err, context.Canceled) || out.Embeddings != nil || out.Usage.InputTokens != c.tokens {
			t.Errorf("%d %s: %+v, %v", c.status, c.body, out, err)
		}
	}
}

// net/http refuses such a redirect itself and closes the body, so the usage is lost.
func TestRedirectWithoutAnAddress(t *testing.T) {
	// Arrange
	s := &server{status: 302, body: two, header: http.Header{"Location": {"http://[::1"}}}

	// Act
	out, err := start(t, s, nil).Embed(t.Context(), texts(embedding.Document, "a", "b"))

	// Assert
	if !errors.Is(err, ragy.ErrUnavailable) || out.Embeddings != nil || out.Usage != (embedding.Usage{}) ||
		s.calls.Load() != 1 {
		t.Fatalf("%+v, %v, %d calls", out, err, s.calls.Load())
	}
}

// countingTransport shows that the calls go through the client of the host.
type countingTransport struct{ calls atomic.Int64 }

func (c *countingTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	c.calls.Add(1)
	return http.DefaultTransport.RoundTrip(r)
}

func TestTransportOfTheHostIsUsed(t *testing.T) {
	// Arrange
	transport := &countingTransport{}
	s := &server{body: two}
	client := start(t, s, func(c *compatible.Config) { c.HTTPClient = &http.Client{Transport: transport} })

	// Act
	_, err := client.Embed(t.Context(), texts(embedding.Document, "a", "b"))

	// Assert
	if err != nil || transport.calls.Load() != 1 || s.calls.Load() != 1 {
		t.Fatalf("%v, %d calls of the transport, %d of the server", err, transport.calls.Load(), s.calls.Load())
	}
}

func TestRejectedBeforeTheNetwork(t *testing.T) {
	prefixes := func(c *compatible.Config) { c.QueryPrefix = "query: " }
	limits := func(l embedding.Limits) func(*compatible.Config) {
		return func(c *compatible.Config) { c.Limits = l }
	}
	bounded := texts(embedding.Query, "a")
	bounded.RequireRemoteTokenBound = true
	for name, c := range map[string]struct {
		change  func(*compatible.Config)
		request dense.Request
		want    error
	}{
		"token bound":           {nil, bounded, ragy.ErrUnsupported},
		"similarity and a rule": {prefixes, texts(embedding.Similarity, "a"), ragy.ErrUnsupported},
		"similarity and the query rule": {func(c *compatible.Config) { c.QueryPrefix = "query: " },
			texts(embedding.Similarity, "a"), ragy.ErrUnsupported},
		"similarity and the document rule": {func(c *compatible.Config) { c.DocumentPrefix = "passage: " },
			texts(embedding.Similarity, "a"), ragy.ErrUnsupported},
		"no purpose":           {nil, texts("", "a"), ragy.ErrUnsupported},
		"no inputs":            {nil, texts(embedding.Query), ragy.ErrEmptyText},
		"blank input":          {nil, texts(embedding.Query, " "), ragy.ErrInvalidArgument},
		"blank input and rule": {prefixes, texts(embedding.Query, " "), ragy.ErrInvalidArgument},
		"inputs":               {limits(embedding.Limits{MaxInputs: 1}), texts(embedding.Query, "a", "b"), ragy.ErrInvalidArgument},
		"input bytes":          {limits(embedding.Limits{MaxInputBytes: 2}), texts(embedding.Query, "abc"), ragy.ErrInvalidArgument},
		"request bytes":        {limits(embedding.Limits{MaxRequestBytes: 20}), texts(embedding.Query, "a"), ragy.ErrInvalidArgument},
		"bytes of the rule": {func(c *compatible.Config) {
			c.QueryPrefix, c.Limits = "query: ", embedding.Limits{MaxInputBytes: 5}
		}, texts(embedding.Query, "a"), ragy.ErrInvalidArgument},
	} {
		s := &server{body: two}
		out, err := start(t, s, c.change).Embed(t.Context(), c.request)
		if !errors.Is(err, c.want) || out.Embeddings != nil || s.calls.Load() != 0 {
			t.Errorf("%s: %+v, %v, %d calls", name, out, err, s.calls.Load())
		}
	}
}

func TestConfig(t *testing.T) {
	valid := compatible.Config{BaseURL: "http://localhost:8080/v1", Space: space()}
	if _, err := compatible.New(valid); err != nil {
		t.Fatal(err)
	}
	for name, change := range map[string]func(*compatible.Config){
		"no address":         func(c *compatible.Config) { c.BaseURL = "" },
		"no scheme":          func(c *compatible.Config) { c.BaseURL = "localhost:8080/v1" },
		"another scheme":     func(c *compatible.Config) { c.BaseURL = "ftp://localhost/v1" },
		"credentials":        func(c *compatible.Config) { c.BaseURL = "http://user:pass@localhost/v1" },
		"query":              func(c *compatible.Config) { c.BaseURL = "http://localhost/v1?key=1" },
		"fragment":           func(c *compatible.Config) { c.BaseURL = "http://localhost/v1#x" },
		"whole endpoint":     func(c *compatible.Config) { c.BaseURL = "http://localhost/v1/embeddings" },
		"whole endpoint/":    func(c *compatible.Config) { c.BaseURL = "http://localhost/v1/embeddings/" },
		"raw letters":        func(c *compatible.Config) { c.BaseURL = "http://localhost/команда/v1" },
		"raw and escaped":    func(c *compatible.Config) { c.BaseURL = "http://localhost/команда%2Fone/v1" },
		"raw space":          func(c *compatible.Config) { c.BaseURL = "http://localhost/a b%2Fc/v1" },
		"dots":               func(c *compatible.Config) { c.BaseURL = "http://localhost/team/../v1" },
		"dots at the end":    func(c *compatible.Config) { c.BaseURL = "http://localhost/v1/.." },
		"key of two lines":   func(c *compatible.Config) { c.APIKey = "a\nX-Other: b" },
		"no model":           func(c *compatible.Config) { c.Space.Model = "" },
		"no dimension":       func(c *compatible.Config) { c.Space.Dimension = 0 },
		"negative limit":     func(c *compatible.Config) { c.Limits.MaxInputs = -1 },
		"broken rule":        func(c *compatible.Config) { c.QueryPrefix = "\xff" },
		"broken second rule": func(c *compatible.Config) { c.DocumentPrefix = "\xff" },
	} {
		cfg := valid
		change(&cfg)
		if c, err := compatible.New(cfg); err == nil || c != nil {
			t.Errorf("%s is accepted", name)
		}
	}
}

// The SDK resolves the path itself, so every admitted address must reach the server unchanged.
func TestPathOfTheHostIsKept(t *testing.T) {
	for _, path := range []string{"", "/", "/v1", "/v1/", "/team%20one/v1", "/%D0%BA%2Fone/v1", "/%d0%ba/v1", "/v1//", "/a//b", "/v1..2",
		"/team%2Fone/v1", "/v1%2f", "/v1%2F/", "/team%3Bone/v1", "/team%40one/v1", "/a%2Bb/v1", "/a(b)!*/v1", "/a;b/v1", "/team/%2e%2e/v1", "/a%2F..%2Fb/v1", "/v1%2Fembeddings"} {
		// Arrange
		s := &server{body: two}
		client := start(t, s, func(c *compatible.Config) { c.BaseURL = strings.TrimSuffix(c.BaseURL, "/v1") + path })
		sent, err := url.Parse(strings.TrimSuffix(path, "/") + "/embeddings")
		if err != nil {
			t.Fatal(err)
		}

		// Act
		_, err = client.Embed(t.Context(), texts(embedding.Document, "a", "b"))

		// Assert
		if want := "POST " + sent.EscapedPath(); err != nil || s.path != want {
			t.Errorf("%q: %q, want %q, %v", path, s.path, want, err)
		}
	}
}

func TestCloudEnvironmentIsNotUsed(t *testing.T) {
	// Arrange: a "cloud" that must stay unused and every variable that the SDK reads.
	cloud := &server{body: two}
	cloudHost := httptest.NewServer(cloud)
	defer cloudHost.Close()
	for name, value := range map[string]string{
		"OPENAI_API_KEY": "sk-cloud-secret", "OPENAI_ADMIN_KEY": "admin-cloud-secret", "OPENAI_ORG_ID": "org-cloud-secret",
		"OPENAI_PROJECT_ID": "project-cloud-secret", "OPENAI_WEBHOOK_SECRET": "hook-cloud-secret",
		"OPENAI_CUSTOM_HEADERS": "X-Cloud: cloud-secret", "OPENAI_BASE_URL": cloudHost.URL,
	} {
		t.Setenv(name, value)
	}
	for _, key := range []string{"", "local-key"} {
		s := &server{body: two}
		client := start(t, s, func(c *compatible.Config) { c.APIKey = key })

		// Act
		_, err := client.Embed(t.Context(), texts(embedding.Document, "a", "b"))

		// Assert
		if err != nil || s.calls.Load() != 1 || cloud.calls.Load() != 0 {
			t.Fatalf("%v, local %d, cloud %d", err, s.calls.Load(), cloud.calls.Load())
		}
		if strings.Contains(fmt.Sprint(s.sent), "cloud") || strings.Contains(s.last, "cloud") {
			t.Fatalf("a cloud setting is sent: %v", s.sent)
		}
		var want []string
		if key != "" {
			want = []string{"Bearer " + key}
		}
		if !slices.Equal(s.sent["Authorization"], want) {
			t.Fatalf("Authorization %q", s.sent["Authorization"])
		}
	}
}

func TestFailureIsOneCallWithoutSecrets(t *testing.T) {
	other := &server{body: two}
	otherHost := httptest.NewServer(other)
	defer otherHost.Close()
	for _, status := range []int{301, 302, 307, 308, 400, 401, 404, 408, 409, 413, 422, 424, 429, 500, 503} {
		// Arrange
		s := &server{status: status, body: `{"message":"text-secret"}`,
			header: http.Header{"Location": {otherHost.URL}, "Retry-After": {"0"}}}
		host := &http.Client{}
		client := start(t, s, func(c *compatible.Config) { c.APIKey, c.HTTPClient = "key-secret", host })

		// Act
		out, err := client.Embed(t.Context(), texts(embedding.Query, "text-secret"))

		// Assert
		if err == nil || out.Embeddings != nil || out.Usage != (embedding.Usage{}) || s.calls.Load() != 1 ||
			other.calls.Load() != 0 {
			t.Fatalf("%d: %+v, %v, %d calls, %d to another host", status, out, err, s.calls.Load(), other.calls.Load())
		}
		class := ragy.ErrProtocol
		switch {
		case status == http.StatusTooManyRequests || status >= 500:
			class = ragy.ErrUnavailable
		case status >= 400:
			class = ragy.ErrInvalidArgument
		}
		if !errors.Is(err, class) {
			t.Fatalf("%d: %v, want %v", status, err, class)
		}
		if text := err.Error(); strings.Contains(text, "secret") || strings.Contains(text, "127.0.0.1") {
			t.Fatalf("%d: private data in %q", status, text)
		}
		if host.CheckRedirect != nil {
			t.Fatal("the client of the host is changed")
		}
	}
}

func TestParallelCallsKeepTheirAnswers(t *testing.T) {
	// Arrange: the vector depends on the text, so a mixed answer is visible.
	host := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var request struct {
			Input []string `json:"input"`
		}
		_ = json.NewDecoder(r.Body).Decode(&request)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"data":[{"index":0,"embedding":[1,%s]}]}`, request.Input[0])
	}))
	defer host.Close()
	client, err := compatible.New(compatible.Config{BaseURL: host.URL, Space: space()})
	if err != nil {
		t.Fatal(err)
	}
	var group sync.WaitGroup
	for i := range 32 {
		group.Go(func() {
			// Act
			out, err := client.Embed(t.Context(), texts(embedding.Query, strconv.Itoa(i)))

			// Assert
			if err != nil || out.Embeddings[0].Vector[1] != float32(i) {
				t.Errorf("%d: %+v, %v", i, out, err)
			}
		})
	}
	group.Wait()
}

func TestRedirectIsNotFollowed(t *testing.T) {
	other := &server{body: two}
	otherHost := httptest.NewServer(other)
	defer otherHost.Close()
	// The SDK itself guards only a request with a key that goes to another host.
	for name, location := range map[string]string{"another host": otherHost.URL, "same host": "/v1/embeddings/"} {
		for _, key := range []string{"", "key-secret"} {
			for _, status := range []int{301, 302, 303, 307, 308} {
				// Arrange
				s := &server{status: status, header: http.Header{"Location": {location}}}
				client := start(t, s, func(c *compatible.Config) { c.APIKey = key })

				// Act
				_, err := client.Embed(t.Context(), texts(embedding.Query, "a"))

				// Assert
				if err == nil || s.calls.Load() != 1 || other.calls.Load() != 0 {
					t.Errorf(
						"%s, key %q, %d: %v, %d and %d calls",
						name,
						key,
						status,
						err,
						s.calls.Load(),
						other.calls.Load(),
					)
				}
			}
		}
	}
}

func TestStoppedServerCancellationAndTimeout(t *testing.T) {
	t.Run("stopped", func(t *testing.T) {
		host := httptest.NewServer(http.NotFoundHandler())
		c, err := compatible.New(compatible.Config{BaseURL: host.URL + "/v1", Space: space(), APIKey: "key-secret"})
		if err != nil {
			t.Fatal(err)
		}
		host.Close()
		_, err = c.Embed(t.Context(), texts(embedding.Query, "a"))
		if !errors.Is(err, ragy.ErrUnavailable) || strings.Contains(err.Error(), "127.0.0.1") {
			t.Fatalf("%v", err)
		}
	})
	t.Run("cancelled before", func(t *testing.T) {
		s := &server{body: two}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err := start(t, s, nil).Embed(ctx, texts(embedding.Query, "a"))
		if !errors.Is(err, context.Canceled) || s.calls.Load() != 0 {
			t.Fatalf("%v, %d calls", err, s.calls.Load())
		}
	})
	t.Run("cancelled during", func(t *testing.T) {
		s := &server{body: two, delay: time.Minute}
		ctx, cancel := context.WithCancel(t.Context())
		time.AfterFunc(50*time.Millisecond, cancel)
		_, err := start(t, s, nil).Embed(ctx, texts(embedding.Query, "a"))
		if !errors.Is(err, context.Canceled) || s.calls.Load() > 1 {
			t.Fatalf("%v, %d calls", err, s.calls.Load())
		}
	})
	t.Run("timeout", func(t *testing.T) {
		s := &server{body: two, delay: time.Minute}
		c := start(t, s, func(c *compatible.Config) { c.Limits.Timeout = 50 * time.Millisecond })
		_, err := c.Embed(t.Context(), texts(embedding.Query, "a"))
		if !errors.Is(err, context.DeadlineExceeded) || s.calls.Load() > 1 {
			t.Fatalf("%v, %d calls", err, s.calls.Load())
		}
	})
	t.Run("large answer", func(t *testing.T) {
		s := &server{body: two}
		c := start(t, s, func(c *compatible.Config) { c.Limits.MaxResponseBytes = 40 })
		out, err := c.Embed(t.Context(), texts(embedding.Query, "a", "b"))
		if !errors.Is(err, ragy.ErrProtocol) || out.Embeddings != nil || out.Usage.InputTokens != 7 {
			t.Fatalf("%+v, %v", out, err)
		}
	})
}

func TestAnotherConfigurationIsAnotherSpace(t *testing.T) {
	// Arrange: the same model and width, only the preparation rule differs.
	embed := func(configuration, prefix string) dense.Embedding {
		c := start(t, &server{body: `{"data":[{"index":0,"embedding":[1,0]}]}`}, func(c *compatible.Config) {
			c.Space.Configuration, c.QueryPrefix, c.DocumentPrefix = configuration, prefix, prefix
		})
		out, err := c.Embed(t.Context(), texts(embedding.Query, "a"))
		if err != nil {
			t.Fatal(err)
		}
		return out.Embeddings[0]
	}
	before, after := embed("prefixes-1", ""), embed("prefixes-2", "query: ")

	// Act
	same, sameErr := dense.Similarity(t.Context(), before, before)
	_, err := dense.Similarity(t.Context(), before, after)

	// Assert
	if sameErr != nil || math.Abs(same-1) > 1e-6 || err == nil {
		t.Fatalf("same %v %v, mixed %v", same, sameErr, err)
	}
}
