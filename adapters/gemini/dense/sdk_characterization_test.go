package dense

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/genai"

	media "github.com/skosovsky/ragy/adapters/gemini/multimodal"
	root "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
	"github.com/skosovsky/ragy/multimodal"
)

func TestSDKEmbeddingUsageMetadata(t *testing.T) {
	// Arrange.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `{"embeddings":[{"values":[1,2]}],"usageMetadata":{"promptTokenCount":7}}`)
	}))
	t.Cleanup(server.Close)
	sdk := newSDK("fixture", server.URL, server.Client())
	if sdk == nil {
		t.Fatal("missing SDK client")
	}
	// Act.
	result, err := sdk.Models.EmbedContent(t.Context(), "gemini-embedding-001", genai.Text("text"), nil)
	// Assert.
	if err != nil || result == nil || result.UsageMetadata == nil || result.UsageMetadata.PromptTokenCount != 7 {
		t.Fatalf("missing SDK usage metadata: %+v %v", result, err)
	}
}

func TestUnverifiedFieldsDoNotImplyUsage(t *testing.T) {
	for _, extra := range []string{`,"model":"contradictory"`, `,"shape":[2]`} {
		t.Run(extra, func(t *testing.T) {
			// Arrange.
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				_, _ = io.WriteString(w, `{"embeddings":[{"values":[1,2]}]`+extra+`}`)
			}))
			t.Cleanup(server.Close)
			client, err := New(Config{SDK: newSDK("fixture", server.URL, nil), Space: profile("gemini-embedding-001")})
			if err != nil {
				t.Fatal(err)
			}
			// Act.
			result, err := client.Embed(
				context.Background(),
				root.Request{Inputs: []string{"text"}, Purpose: embedding.Query},
			)
			// Assert: model and shape cannot establish usage.
			if err != nil || len(result.Embeddings) != 1 || result.Usage.InputTokensKnown {
				t.Fatalf("SDK-L03 changed: %+v %v", result, err)
			}
		})
	}
}

func TestSDKL01ResponseRepresentationBound(t *testing.T) {
	// Arrange: wire bytes exceed cap but the public SDK DTO fits.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(
			w,
			strings.Repeat(
				" ",
				4096,
			)+`{"unused":"`+strings.Repeat(
				"x",
				4096,
			)+`","embeddings":[{"values":[1,2],"shape":[2]}]}`,
		)
	}))
	t.Cleanup(server.Close)
	client, err := New(
		Config{
			SDK:    newSDK("fixture", server.URL, nil),
			Space:  profile("gemini-embedding-001"),
			Limits: embedding.Limits{MaxResponseBytes: 2048},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	result, err := client.Embed(context.Background(), root.Request{Inputs: []string{"text"}, Purpose: embedding.Query})
	// Assert: SDK-L01/L03 accepted, not a strict retained-wire guarantee.
	if err != nil || len(result.Embeddings) != 1 {
		t.Fatalf("representation/shape characterization changed: %+v %v", result, err)
	}
}

func TestUpstreamGeminiUsage(t *testing.T) {
	for _, tc := range []struct{ version, want string }{{"", "v1"}, {"v1beta", "v1beta"}} {
		t.Run(tc.want, func(t *testing.T) { checkGeminiUsage(t, tc.version, tc.want) })
	}
}

func checkGeminiUsage(t *testing.T, version, want string) {
	t.Helper()
	// Arrange.
	const model = "gemini-embedding-2"
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.Method != http.MethodPost || r.URL.Path != "/"+want+"/models/"+model+":batchEmbedContents" {
			t.Errorf("unexpected route %s %s", r.Method, r.URL.Path)
		}
		_, _ = io.WriteString(w, `{"embeddings":[{"values":[1,2]}],"usageMetadata":{"promptTokenCount":7}}`)
	}))
	t.Cleanup(server.Close)
	sdk, err := genai.NewClient(
		t.Context(),
		&genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "fixture",
			HTTPClient:  server.Client(),
			HTTPOptions: genai.HTTPOptions{BaseURL: server.URL, APIVersion: version},
		},
	)
	if err != nil {
		t.Fatal(err)
	}
	c, err := New(Config{SDK: sdk, Space: profile(model)})
	if err != nil {
		t.Fatal(err)
	}
	mm, err := media.New(media.Config{SDK: sdk, Space: profile(model)})
	if err != nil {
		t.Fatal(err)
	}
	request := multimodal.Request{
		Purpose: embedding.Document,
		Inputs: []multimodal.Input{
			{Parts: []multimodal.Part{{Kind: multimodal.PartBytes, MIME: "image/png", Bytes: []byte("image")}}},
		},
	}
	// Act.
	dto, sdkErr := sdk.Models.EmbedContent(t.Context(), model, genai.Text("test"), nil)
	out, err := c.Embed(t.Context(), root.Request{Inputs: []string{"test"}, Purpose: embedding.Query})
	image, imageErr := mm.Embed(t.Context(), request)
	// Assert.
	if sdkErr != nil || dto == nil || dto.UsageMetadata == nil || dto.UsageMetadata.PromptTokenCount != 7 {
		t.Fatalf("SDK usage missing %v", sdkErr)
	}
	if err != nil || calls.Load() != 3 || len(out.Embeddings) != 1 || !out.Usage.InputTokensKnown ||
		out.Usage.InputTokens != 7 ||
		out.Usage.BilledUnitsKnown {
		t.Errorf("usage=%+v err=%v calls=%d", out.Usage, err, calls.Load())
	}
	if imageErr != nil || len(image.Embeddings) != 1 || !image.Usage.InputTokensKnown || image.Usage.InputTokens != 7 ||
		image.Usage.BilledUnitsKnown {
		t.Errorf("image usage=%+v err=%v", image.Usage, imageErr)
	}
}
