package dense

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	rootdense "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

// Wire contract verified 2026-12-24 against the OpenAPI document 2026.12.22.1811 of
// https://api.jina.ai. These fixtures do not attest a live service.
const (
	v3      = "jina-embeddings-v3"
	v5Small = "jina-embeddings-v5-text-small"
	v5Nano  = "jina-embeddings-v5-text-nano"
)

type exchange struct{ method, path, authorization, body string }

// serve answers every call with one body and shows the last request.
func serve(t *testing.T, response string) (string, *exchange) {
	t.Helper()
	last := &exchange{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		*last = exchange{r.Method, r.URL.Path, r.Header.Get("Authorization"), string(body)}
		_, _ = io.WriteString(w, response)
	}))
	t.Cleanup(server.Close)
	return server.URL, last
}

func spaceOf(model string, dimension int) embedding.Space {
	space := testSpace()
	space.Model, space.Dimension = model, dimension
	return space
}

func clientOf(t *testing.T, url, model string, dimension int) *Client {
	t.Helper()
	c, err := New(Config{APIKey: "secret", Space: spaceOf(model, dimension), BaseURL: url})
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// unit is a vector with one at the given place.
func unit(dimension, place int) []float32 {
	vector := make([]float32, dimension)
	vector[place] = 1
	return vector
}

func answer(t *testing.T, model string, items ...any) string {
	t.Helper()
	body, err := json.Marshal(map[string]any{
		"model": model, "object": "list", "data": items,
		"usage": map[string]int{"total_tokens": 7, "prompt_tokens": 7},
	})
	if err != nil {
		t.Fatal(err)
	}
	return string(body)
}

func item(index int, vector any) map[string]any {
	return map[string]any{"object": "embedding", "index": index, "embedding": vector}
}

func TestExactRequestOfEveryProfile(t *testing.T) {
	for _, profile := range []struct {
		model     string
		dimension int
		tail      string
	}{
		{v3, 1024, `"late_chunking":false`},
		{v5Small, 1024, `"normalized":true,"truncate":false`},
		{v5Nano, 768, `"normalized":true,"truncate":false`},
	} {
		for purpose, task := range map[embedding.Purpose]string{
			embedding.Query:      "retrieval.query",
			embedding.Document:   "retrieval.passage",
			embedding.Similarity: "text-matching",
		} {
			for inputs, texts := range map[string][]string{
				`["one"]`: {"one"}, `["one","два","three"]`: {"one", "два", "three"},
			} {
				t.Run(fmt.Sprintf("%s/%s/%d", profile.model, purpose, len(texts)), func(t *testing.T) {
					checkExchange(t, profile.model, profile.dimension, purpose, texts, fmt.Sprintf(
						`{"model":%q,"input":%s,"dimensions":%d,"task":%q,"embedding_type":"float",%s}`,
						profile.model, inputs, profile.dimension, task, profile.tail))
				})
			}
		}
	}
}

func checkExchange(
	t *testing.T, model string, dimension int, purpose embedding.Purpose, texts []string, want string,
) {
	t.Helper()
	// Arrange: the service answers in the reverse order.
	var items []any
	for i := range slices.Backward(texts) {
		items = append(items, item(i, unit(dimension, i)))
	}
	url, got := serve(t, answer(t, model, items...))
	c := clientOf(t, url, model, dimension)

	// Act
	result, err := c.Embed(t.Context(), rootdense.Request{Inputs: texts, Purpose: purpose})

	// Assert
	if err != nil || len(result.Embeddings) != len(texts) {
		t.Fatalf("%d embeddings, %v", len(result.Embeddings), err)
	}
	if expected := (exchange{http.MethodPost, "/embeddings", "Bearer secret", want}); *got != expected {
		t.Fatalf("got\n%+v\nwant\n%+v", *got, expected)
	}
	for i, e := range result.Embeddings {
		if e.Space != c.Space() || len(e.Vector) != dimension || e.Vector[i] != 1 {
			t.Fatalf("embedding %d is out of order", i)
		}
	}
	if result.Usage != (embedding.Usage{InputTokens: 7, InputTokensKnown: true}) {
		t.Fatalf("usage %+v", result.Usage)
	}
}

func TestProfilesAdmitOnlyTheirDimensions(t *testing.T) {
	trained := map[string][]int{
		v5Small: {32, 64, 128, 256, 512, 768, 1024},
		v5Nano:  {32, 64, 128, 256, 512, 768},
	}
	for model, admitted := range trained {
		for dimension := 1; dimension <= 1100; dimension++ {
			_, err := New(Config{APIKey: "key", Space: spaceOf(model, dimension)})
			want := slices.Contains(admitted, dimension)
			if (err == nil) != want || (!want && !errors.Is(err, ragy.ErrUnsupported)) {
				t.Errorf("%s with %d: %v", model, dimension, err)
			}
		}
	}
}

func TestOtherModelsAreNotReplaced(t *testing.T) {
	for _, model := range []string{
		"jina-embeddings-v5-text", "jina-embeddings-v5-text-base", "jina-embeddings-v5-omni-small",
		"jina-embeddings-v5-omni-nano", "jina-embeddings-v5.1-omni-small", "jina-embeddings-v4",
		"jina-colbert-v2", "JINA-EMBEDDINGS-V5-TEXT-SMALL", " " + v5Small,
	} {
		if _, err := New(Config{APIKey: "key", Space: spaceOf(model, 512)}); err == nil {
			t.Errorf("accepted %q", model)
		}
	}
	if _, err := New(
		Config{APIKey: "key", Model: v5Nano, Space: spaceOf(v5Small, 768)},
	); !errors.Is(err, ragy.ErrInvalidArgument) {
		t.Errorf("two models: %v", err)
	}
}

func TestV5RejectsBeforeDispatch(t *testing.T) {
	var calls atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { calls.Add(1) }))
	defer server.Close()
	for _, model := range []string{v5Small, v5Nano} {
		c, err := New(Config{
			APIKey: "secret", Space: spaceOf(model, 32), BaseURL: server.URL,
			Limits: embedding.Limits{MaxInputs: 2, MaxInputBytes: 8},
		})
		if err != nil {
			t.Fatal(err)
		}
		for name, request := range map[string]rootdense.Request{
			"purpose":     {Inputs: []string{"a"}, Purpose: "classification"},
			"no purpose":  {Inputs: []string{"a"}},
			"no inputs":   {Purpose: embedding.Query},
			"blank":       {Inputs: []string{"a", " "}, Purpose: embedding.Query},
			"many inputs": {Inputs: []string{"a", "b", "c"}, Purpose: embedding.Query},
			"many bytes":  {Inputs: []string{"123456789"}, Purpose: embedding.Query},
			"token bound": {Inputs: []string{"a"}, Purpose: embedding.Query, RequireRemoteTokenBound: true},
		} {
			if out, rejected := c.Embed(t.Context(), request); rejected == nil || len(out.Embeddings) != 0 {
				t.Errorf("%s %s: %v", model, name, rejected)
			}
		}
	}
	if calls.Load() != 0 {
		t.Fatalf("%d calls", calls.Load())
	}
}

func TestV5RejectedAnswerKeepsOnlyUsage(t *testing.T) {
	good := unit(32, 0)
	with := func(value string) json.RawMessage {
		return json.RawMessage("[" + value + strings.Repeat(",0", 31) + "]")
	}
	for name, items := range map[string][]any{
		"missing":        {item(0, good)},
		"repeated":       {item(0, good), item(0, good)},
		"beyond":         {item(0, good), item(2, good)},
		"negative":       {item(0, good), item(-1, good)},
		"no index":       {item(0, good), map[string]any{"embedding": good}},
		"extra":          {item(0, good), item(1, good), item(2, good)},
		"narrow":         {item(0, good), item(1, good[:31])},
		"wide":           {item(0, good), item(1, append(unit(32, 0), 0))},
		"empty":          {item(0, good), item(1, []float32{})},
		"null vector":    {item(0, good), item(1, nil)},
		"null number":    {item(0, good), item(1, with("null"))},
		"text number":    {item(0, good), item(1, with(`"1"`))},
		"boolean":        {item(0, good), item(1, with("true"))},
		"overflow":       {item(0, good), item(1, with("1e39"))},
		"base64":         {item(0, good), item(1, "AACAPw==")},
		"without vector": {item(0, good), map[string]any{"index": 1}},
	} {
		for _, model := range []string{v3, v5Small, v5Nano} {
			t.Run(name+"/"+model, func(t *testing.T) {
				// Arrange
				var calls atomic.Int64
				body := answer(t, model, items...)
				server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					calls.Add(1)
					_, _ = io.WriteString(w, body)
				}))
				defer server.Close()

				// Act
				out, err := clientOf(t, server.URL, model, 32).Embed(
					t.Context(), rootdense.Request{Inputs: []string{"a", "b"}, Purpose: embedding.Document})

				// Assert
				if !errors.Is(err, ragy.ErrProtocol) || out.Embeddings != nil || calls.Load() != 1 {
					t.Fatalf("error %v, %d embeddings, %d calls", err, len(out.Embeddings), calls.Load())
				}
				if !out.Usage.InputTokensKnown || out.Usage.InputTokens != 7 {
					t.Fatalf("usage %+v", out.Usage)
				}
			})
		}
	}
}

func TestV5AnswerOfAnotherModelOrCutShort(t *testing.T) {
	whole := answer(t, v5Small, item(0, unit(32, 0)))
	for name, c := range map[string]struct {
		body  string
		usage bool
	}{
		"nano instead of small": {strings.Replace(whole, v5Small, v5Nano, 1), true},
		"v3 instead of small":   {strings.Replace(whole, v5Small, v3, 1), true},
		"cut in the vector":     {whole[:len(whole)/2], false},
		"cut at the end":        {whole[:len(whole)-1], false},
		"empty":                 {"", false},
	} {
		t.Run(name, func(t *testing.T) {
			url, _ := serve(t, c.body)
			out, err := clientOf(t, url, v5Small, 32).Embed(
				t.Context(), rootdense.Request{Inputs: []string{"a"}, Purpose: embedding.Query})
			if !errors.Is(err, ragy.ErrProtocol) || out.Embeddings != nil || out.Usage.InputTokensKnown != c.usage {
				t.Fatalf("%+v, %v", out, err)
			}
		})
	}
}

// Equal length does not make two models comparable.
func TestSpacesOfEqualDimensionDoNotMix(t *testing.T) {
	for _, models := range [][2]string{{v3, v5Small}, {v5Small, v5Nano}, {v3, v5Nano}} {
		var embeddings []rootdense.Embedding
		for _, model := range models {
			url, _ := serve(t, answer(t, model, item(0, unit(768, 0))))
			out, err := clientOf(t, url, model, 768).Embed(
				t.Context(), rootdense.Request{Inputs: []string{"a"}, Purpose: embedding.Query})
			if err != nil {
				t.Fatal(err)
			}
			embeddings = append(embeddings, out.Embeddings[0])
		}
		if _, err := rootdense.Similarity(t.Context(), embeddings[0], embeddings[1]); err == nil {
			t.Errorf("%v were compared", models)
		}
		if _, err := rootdense.Similarity(t.Context(), embeddings[0], embeddings[0]); err != nil {
			t.Errorf("%s with itself: %v", models[0], err)
		}
	}
}

func TestV5MakesOneCall(t *testing.T) {
	for name, status := range map[string]int{
		"too long input": http.StatusBadRequest, "redirect": http.StatusTemporaryRedirect,
		"rate limit": http.StatusTooManyRequests, "unavailable": http.StatusServiceUnavailable,
	} {
		t.Run(name, func(t *testing.T) {
			var calls atomic.Int64
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				calls.Add(1)
				w.Header().Set("Location", "/embeddings")
				w.Header().Set("Retry-After", "0")
				w.WriteHeader(status)
				_, _ = io.WriteString(w, `{"detail":"INPUT_TOKEN_LIMIT_EXCEEDED private-input secret"}`)
			}))
			defer server.Close()
			out, err := clientOf(t, server.URL, v5Nano, 32).Embed(
				t.Context(), rootdense.Request{Inputs: []string{"private-input"}, Purpose: embedding.Document})
			if err == nil || out.Embeddings != nil || calls.Load() != 1 {
				t.Fatalf("error %v, %d calls", err, calls.Load())
			}
			if strings.Contains(err.Error(), "private-input") || strings.Contains(err.Error(), "secret") {
				t.Fatalf("the error shows data: %v", err)
			}
		})
	}
}

func TestV5StopsWithItsContext(t *testing.T) {
	for name, limit := range map[string]func(context.Context) (context.Context, context.CancelFunc){
		"cancelled": context.WithCancel,
		"deadline": func(ctx context.Context) (context.Context, context.CancelFunc) {
			return context.WithTimeout(ctx, 50*time.Millisecond)
		},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			ctx, cancel := limit(t.Context())
			defer cancel()
			var calls atomic.Int64
			release := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
				calls.Add(1)
				if name == "cancelled" {
					cancel()
				}
				<-release
			}))
			defer server.Close()
			defer close(release)

			// Act
			out, err := clientOf(t, server.URL, v5Small, 32).Embed(
				ctx, rootdense.Request{Inputs: []string{"a"}, Purpose: embedding.Query})

			// Assert
			if !errors.Is(err, ctx.Err()) || out.Embeddings != nil || out.Usage.InputTokensKnown || calls.Load() != 1 {
				t.Fatalf("%+v, %v, %d calls", out, err, calls.Load())
			}
		})
	}
}
