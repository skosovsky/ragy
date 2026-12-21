package retrieval_test

import (
	"context"
	"errors"
	"reflect"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/internal/gateprofile"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func TestAuditFinalGate(t *testing.T) {
	for _, path := range []string{"cache", "artifact"} {
		for _, scenario := range []string{"expire", "late", "revoke", "cancel", "both"} {
			t.Run(path+"/"+scenario, func(t *testing.T) {
				checkFinalGate(t, path, scenario)
			})
		}
	}
}

func checkFinalGate(t *testing.T, path, scenario string) {
	t.Helper()
	// Arrange. Two tenants with the same query. Source locators travel with the admitted text.
	clock := &cacheClock{instant: time.Unix(100, 0)}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	calls, interrupt := 0, -1
	var delay time.Duration
	deadline := clock.now().Add(10 * time.Second)
	authority := access.AuthorityFunc(func(context.Context, access.Snapshot) error {
		calls++
		if delay > 0 {
			<-time.After(delay)
		}
		if calls != interrupt {
			return nil
		}
		return interruptRead(scenario, clock, cancel)
	})
	backend, deliver := warmDelivery(ctx, t, path, clock, authority)
	// Calibrate the final authority callback using a successful, otherwise identical delivery.
	clock.advance(10*time.Second - 1)
	calls = 0
	text, supports, err := deliver()
	if err != nil || text == "" || supports == 0 || calls == 0 {
		t.Fatalf("calibration bytes=%d supports=%d calls=%d err=%v", len(text), supports, calls, err)
	}
	if scenario == "expire" {
		gateprofile.Measure(t, &calls, &delay, func() (int, error) {
			body, n, callErr := deliver()
			if body == "" {
				t.Fatal("empty delivery")
			}
			return n, callErr
		})
	}
	clock.advance(-10*time.Second + 1)
	interrupt, calls = calls, 0
	// Act. The cache remains live for another 20 seconds after the binding expires.
	text, supports, err = deliver()
	// Assert. No text or citations are permitted after expiry, revocation or cancellation.
	want := ragy.ErrUnavailable
	if scenario == "cancel" {
		want = context.Canceled
	}
	if scenario == "both" && !errors.Is(err, context.Canceled) {
		t.Fatal("lost cancellation")
	}
	if calls != interrupt || backend.calls.Load() != 1 || !access.IsProtectionFailure(err) ||
		!errors.Is(err, want) ||
		text != "" ||
		supports != 0 {
		t.Fatalf(
			"now=%d expires=%d checks=%d/%d backend=%d bytes=%d supports=%d err=%v",
			clock.now().Unix(),
			deadline.Unix(),
			calls,
			interrupt,
			backend.calls.Load(),
			len(text),
			supports,
			err,
		)
	}
}

func interruptRead(scenario string, clock *cacheClock, cancel context.CancelFunc) error {
	switch scenario {
	case "late":
		clock.advance(11 * time.Second)
	case "both":
		cancel()
		clock.advance(10 * time.Second)
	case "expire":
		clock.advance(10 * time.Second)
	case "revoke":
		return ragy.ErrUnavailable
	case "cancel":
		cancel()
	}
	return nil
}

func warmDelivery(
	ctx context.Context,
	t *testing.T,
	path string,
	clock *cacheClock,
	authority access.Authority,
) (*cacheBackend, func() (string, int, error)) {
	t.Helper()
	schema := cacheSchema(t)
	binding := finalGateBinding(t, schema, clock, authority)
	loc := artifactLocation("doc-a")
	loc.Span = source.ByteSpan{Start: 0, End: 6}
	mapping, err := source.OriginalText(loc, "needle")
	if err != nil {
		t.Fatal(err)
	}
	backend := &cacheBackend{schema: schema, documents: []retrieval.Document[cacheMeta]{
		{
			ID:             "doc-a",
			Content:        "needle",
			Meta:           cacheMeta{"tenant": "a"},
			SourceSupports: []source.Locator{loc},
			SourceMapping:  mapping,
		},
		{ID: "doc-b", Content: "needle", Meta: cacheMeta{"tenant": "b"}},
	}}
	cached := newCachedFixture(t, backend, clock, nil)
	req := retrieval.Query[struct{}]{
		Read:    binding,
		Text:    "needle",
		Options: retrieval.RetrieveOptions{TopK: 3},
	}
	warm, err := cached.Retrieve(ctx, req)
	if err != nil || warm.Len() != 1 || warm.Documents()[0].ID != "doc-a" {
		t.Fatal("warm", err)
	}
	return backend, func() (string, int, error) {
		var supports int
		if path == "cache" {
			result, loadErr := cached.Retrieve(ctx, req)
			if !result.IsEmpty() &&
				(loadErr != nil || result.Len() != 1 || result.Documents()[0].ID != "doc-a") {
				t.Fatal("invalid cache delivery")
			}
			if result.IsEmpty() {
				return "", 0, loadErr
			}
			doc := result.Documents()[0]
			return doc.Content, len(doc.SourceSupports), loadErr
		}
		artifact, renderErr := (retrieval.DefaultArtifactRenderer[cacheMeta]{}).Render(
			ctx,
			binding,
			warm,
			retrieval.ArtifactRenderOptions[cacheMeta]{
				Resource:  retrieval.RuneResource(512),
				CloneMeta: cloneCacheMeta,
				Mapping:   func(doc retrieval.Document[cacheMeta]) (source.MappedText, error) { return doc.SourceMapping, nil },
			},
		)
		if renderErr != nil && !reflect.DeepEqual(artifact, retrieval.RetrievalContextArtifact[cacheMeta]{}) {
			t.Fatal("nonzero rejected artifact")
		}
		for _, s := range artifact.Snippets {
			supports += len(s.Supports)
		}
		return artifact.RenderedText, supports, renderErr
	}
}

func finalGateBinding(
	t *testing.T,
	schema filter.Schema,
	clock *cacheClock,
	authority access.Authority,
) access.Binding {
	t.Helper()
	field, err := schema.StringField("tenant")
	if err != nil {
		t.Fatal(err)
	}
	b, err := filter.NewBuilder(schema)
	if err != nil {
		t.Fatal(err)
	}
	mandatory, err := filter.Eq(b, field, "a").Build()
	if err != nil {
		t.Fatal(err)
	}
	binding, err := access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity:    "local",
			PolicyEpoch: 7,
			IssuedAt:    clock.now(),
			ExpiresAt:   clock.now().Add(10 * time.Second),
		},
		Mandatory:   mandatory,
		Schema:      schema,
		Publication: access.CurrentPublication(),
		Now:         clock.now,
		Authority:   authority,
	})
	if err != nil {
		t.Fatal(err)
	}
	return binding
}
