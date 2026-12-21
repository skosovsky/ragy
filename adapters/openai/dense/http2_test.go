package dense

import (
	"net/http"
	"net/http/httptest"
	"testing"

	"golang.org/x/net/http2"

	rootdense "github.com/skosovsky/ragy/dense"
	"github.com/skosovsky/ragy/embedding"
)

func TestIntegrationHostHTTP2Transport(t *testing.T) {
	// Arrange.
	handle := wireHandler(t, embedding.Query)
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.TLS == nil || r.TLS.NegotiatedProtocol != http2.NextProtoTLS || r.ProtoMajor != 2 {
			t.Error("expected HTTP/2 over TLS")
		}
		handle(w, r)
	}))
	server.EnableHTTP2 = true
	server.StartTLS()
	defer server.Close()
	client, err := New(Config{SDK: newSDK("secret", server.URL, server.Client()), Space: testSpace()})
	if err != nil {
		t.Fatal(err)
	}
	// Act.
	result, err := client.Embed(
		t.Context(),
		rootdense.Request{Inputs: []string{"hello", "world"}, Purpose: embedding.Query},
	)
	// Assert.
	if err != nil || len(result.Embeddings) != 2 || !result.Usage.InputTokensKnown || result.Usage.InputTokens != 7 {
		t.Fatalf("HTTP/2 embeddings: %+v, %v", result, err)
	}
}
