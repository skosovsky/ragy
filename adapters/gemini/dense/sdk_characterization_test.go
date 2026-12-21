package dense

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/genai"

	root "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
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

func TestAdapterUnknownUsageAndUnverifiedFields(t *testing.T) {
	for _, extra := range []string{`,"usageMetadata":{"promptTokenCount":7}`, `,"model":"contradictory"`, `,"shape":[2]`} {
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
			// Assert: the adapter currently omits SDK counters and cannot attest model identity.
			if err != nil || len(result.Embeddings) != 1 || result.Usage.InputTokensKnown {
				t.Fatalf("SDK-L03 changed: %+v %v", result, err)
			}
		})
	}
}

func TestSDKL01ResponseRepresentationBound(t *testing.T) {
	// Arrange: wire bytes exceed cap but the public SDK DTO fits.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, strings.Repeat(" ", 4096)+`{"embeddings":[{"values":[1,2],"shape":[2]}]}`)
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
