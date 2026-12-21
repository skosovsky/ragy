package final_test

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/lexical"
	"github.com/skosovsky/ragy/retrieval"
)

type cacheMeta struct {
	Tenant string `json:"tenant"`
}
type cacheLoadBarrier struct {
	retrieval.ResultCache[cacheMeta]

	armed   atomic.Bool
	entered chan struct{}
	release chan struct{}
}

func (s *cacheLoadBarrier) Load(ctx context.Context, key string) (retrieval.CacheEntry[cacheMeta], bool, error) {
	entry, hit, err := s.ResultCache.Load(ctx, key)
	if s.armed.Load() && hit {
		close(s.entered)
		select {
		case <-s.release:
		case <-ctx.Done():
			return retrieval.CacheEntry[cacheMeta]{}, false, ctx.Err()
		}
	}
	return entry, hit, err
}

func TestActualBM25CacheRevocationBetweenLoadAndDeliveryClone(t *testing.T) {
	for _, mode := range []string{"revocation", "expiry", "late", "clone-expiry", "clone-late"} {
		t.Run(mode, func(t *testing.T) { checkCacheFreshness(t, mode) })
	}
}

func checkCacheFreshness(t *testing.T, mode string) {
	t.Helper()
	// Arrange: actual scoped BM25 plus a real memory cache; the wrapper only exposes a deterministic I/O boundary.
	fields := filter.NewSchema()
	tenant, err := fields.String("tenant")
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
	mandatory, err := filter.Eq(builder, tenant, "a").Build()
	if err != nil {
		t.Fatal(err)
	}
	var revoked atomic.Bool
	now := time.Unix(100, 0)
	read, err := access.Scoped(access.ScopedConfig{
		Schema:      schema,
		Mandatory:   mandatory,
		Publication: access.CurrentPublication(),
		Snapshot: access.Snapshot{
			Identity:    "consumer-a",
			PolicyEpoch: 1,
			IssuedAt:    now,
			ExpiresAt:   now.Add(10 * time.Second),
		},
		Now: func() time.Time { return now },
		Authority: access.AuthorityFunc(func(context.Context, access.Snapshot) error {
			if revoked.Load() {
				return ragy.ErrUnavailable
			}
			return nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	index, err := lexical.NewBM25Index[cacheMeta](
		schema,
		lexical.Config[cacheMeta]{SearchFields: []string{"content"}},
		lexical.DefaultTokenizer{},
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	for _, doc := range []retrieval.Document[cacheMeta]{
		{ID: "allowed", Content: "needle", Meta: cacheMeta{Tenant: "a"}},
		{ID: "forbidden", Content: "needle", Meta: cacheMeta{Tenant: "b"}},
	} {
		if err = index.Upsert(doc); err != nil {
			t.Fatal(err)
		}
	}
	memory, err := retrieval.NewMemoryCache(2, time.Now, func(m cacheMeta) (cacheMeta, error) { return m, nil })
	if err != nil {
		t.Fatal(err)
	}
	barrier := &cacheLoadBarrier{ResultCache: memory, entered: make(chan struct{}), release: make(chan struct{})}
	var clones atomic.Int64
	cached, err := retrieval.NewCachedBackend(retrieval.CacheConfig[struct{}, retrieval.NoRequestMeta, cacheMeta]{
		Next: index, Store: barrier, TTL: 30 * time.Second, Now: time.Now,
		CloneMeta: cloneAtGate(barrier, &clones, &now, mode),
		SnapshotRequest: func(q retrieval.Query[struct{}]) (retrieval.Query[struct{}], error) {
			return retrieval.CopyRequestOptions(q), nil
		},
		Identity: func(context.Context, retrieval.Query[struct{}]) (retrieval.CacheIdentity, error) {
			return retrieval.CacheIdentity{
				Index:         "bm25",
				IndexRevision: "r1",
				Recipe:        "direct",
				Configuration: "fixture",
				Capabilities:  []string{"scope"},
			}, nil
		},
		HostIdentity: func(retrieval.Query[struct{}]) ([]byte, error) { return []byte("host"), nil },
	})
	if err != nil {
		t.Fatal(err)
	}
	query := retrieval.Query[struct{}]{Read: read, Text: "needle", Options: retrieval.RetrieveOptions{TopK: 5}}
	warmed, err := cached.Retrieve(t.Context(), query)
	if err != nil || warmed.Len() != 1 || warmed.Documents()[0].ID != "allowed" {
		t.Fatal("warm scoped cache", err)
	}
	before := clones.Load()
	barrier.armed.Store(true)
	type outcome struct {
		result retrieval.ResultSet[cacheMeta]
		err    error
	}
	done := make(chan outcome, 1)
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	// Act: revoke after an actual cache hit has been loaded, before checkedHit can clone metadata.
	go func() { result, callErr := cached.Retrieve(ctx, query); done <- outcome{result, callErr} }()
	select {
	case <-barrier.entered:
	case <-ctx.Done():
		t.Fatal("cache barrier never reached", ctx.Err())
	}
	interruptHit(mode, &revoked, &now)
	close(barrier.release)
	result := <-done
	// Assert. Only the scenarios expiring within CloneMeta enter that callback.
	assertRejectedHit(t, mode, result.result, result.err, clones.Load()-before)
}

func assertRejectedHit(t *testing.T, mode string, result retrieval.ResultSet[cacheMeta], err error, clones int64) {
	t.Helper()
	if !errors.Is(err, ragy.ErrUnavailable) || !access.IsProtectionFailure(err) || !result.IsEmpty() {
		t.Fatal("stale cache hit delivered", err)
	}
	var expected int64
	if mode == "clone-expiry" || mode == "clone-late" {
		expected = 1
	}
	if clones != expected {
		t.Fatal("unexpected delivery clone count", clones)
	}
}

func cloneAtGate(
	barrier *cacheLoadBarrier,
	clones *atomic.Int64,
	now *time.Time,
	mode string,
) func(cacheMeta) (cacheMeta, error) {
	return func(m cacheMeta) (cacheMeta, error) {
		clones.Add(1)
		if barrier.armed.Load() {
			switch mode {
			case "clone-expiry":
				*now = time.Unix(110, 0)
			case "clone-late":
				*now = time.Unix(111, 0)
			}
		}
		return m, nil
	}
}

func interruptHit(mode string, revoked *atomic.Bool, now *time.Time) {
	switch mode {
	case "revocation":
		revoked.Store(true)
	case "expiry":
		*now = time.Unix(110, 0)
	case "late":
		*now = time.Unix(111, 0)
	}
}
