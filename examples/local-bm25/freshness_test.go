package main

import (
	"context"
	"errors"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/internal/gateprofile"
	"github.com/skosovsky/ragy/lexical"
	r "github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

func ok(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

type clock struct {
	now, deadline  time.Time
	checks, expire int
	at             time.Time
	delay          time.Duration
	onCheck        func() error
}

func binding(t *testing.T) (filter.Schema, access.Binding, *clock) {
	t.Helper()
	fields := filter.NewSchema()
	tenant, e := fields.String("tenant")
	ok(t, e)
	schema, e := fields.Build()
	ok(t, e)
	b, e := filter.NewBuilder(schema)
	ok(t, e)
	must, e := filter.Eq(b, tenant, "a").Build()
	ok(t, e)
	c := &clock{now: time.Unix(100, 0), deadline: time.Unix(110, 0)}
	read, e := access.Scoped(
		access.ScopedConfig{Schema: schema, Mandatory: must, Publication: access.CurrentPublication(),
			Snapshot: access.Snapshot{Identity: "orders", PolicyEpoch: 1, IssuedAt: c.now, ExpiresAt: c.deadline},
			Now:      func() time.Time { return c.now },
			Authority: access.AuthorityFunc(func(context.Context, access.Snapshot) error {
				c.checks++
				if c.delay > 0 {
					<-time.After(c.delay)
				}
				if c.checks == c.expire {
					c.now = c.at
					if c.onCheck != nil {
						return c.onCheck()
					}
				}
				return nil
			}),
		},
	)
	ok(t, e)
	return schema, read, c
}

type tenantID string
type accessList struct{ owner tenantID }
type pageID int
type page struct {
	id   pageID
	text string
}
type library struct {
	loads         int
	wrongRevision bool
}

func (l *library) Describe(_ context.Context, q source.LookupRequest) ([]source.Descriptor[accessList], error) {
	var out []source.Descriptor[accessList]
	for _, v := range q.References {
		out = append(out, source.Descriptor[accessList]{Reference: v, Access: accessList{tenantID(v.Namespace)}})
	}
	return out, nil
}
func (l *library) Load(_ context.Context, q source.LookupRequest) ([]source.Materialized[page], error) {
	var out []source.Materialized[page]
	l.loads++
	for _, v := range q.References {
		if l.wrongRevision {
			v.Revision = "newest"
		}
		out = append(out, source.Materialized[page]{Reference: v, Payload: page{6, "needle"}})
	}
	return out, nil
}
func ref(tenant string) source.Reference {
	return source.Reference{
		Namespace:         tenant,
		Source:            "manual",
		Revision:          "2025",
		Transformation:    "v1",
		AccessFingerprint: "abc",
		Artifact:          "1",
		Representation:    "text",
	}
}
func TestReader(t *testing.T) {
	// Arrange
	schema, read, c := binding(t)
	host := new(library)
	reader, e := source.NewReader(
		source.ReadConfig[accessList, page]{
			Schema:  schema,
			Target:  "manual",
			Catalog: host,
			Loader:  host,
			Attributes: func(a accessList) (filter.RawAttributes, error) {
				return filter.RawAttributes{"tenant": string(a.owner)}, nil
			},
			ClonePayload:    func(p page) (page, error) { return p, nil },
			ValidatePayload: func(source.Reference, page) error { return nil },
		},
	)
	ok(t, e)
	lookup := func(names ...string) ([]source.Materialized[page], error) {
		q := source.LookupRequest{Read: read}
		for _, n := range names {
			q.References = append(q.References, ref(n))
		}
		return reader.Lookup(t.Context(), q)
	}
	// Act
	mixed, denied := lookup("a", "b")
	skipped := host.loads
	host.wrongRevision = true
	wrong, mismatch := lookup("a")
	host.wrongRevision = false
	c.now = c.deadline.Add(-1)
	c.checks = 0
	good, e := lookup("a")
	ok(t, e)
	c.expire, c.checks = c.checks, 0
	c.at = c.deadline
	expired, after := lookup("a")
	// Assert
	if denied == nil || len(mixed) != 0 || skipped != 0 || mismatch == nil || len(wrong) != 0 || len(good) != 1 ||
		good[0].Payload.id != 6 ||
		good[0].Payload.text != "needle" ||
		good[0].Reference != ref("a") {
		t.Fatal("reader admission failed", denied, skipped, mismatch)
	}
	t.Logf(
		"mixed batch loads=%d; replaced revision returned=%d; final gate=%d expired=%t delivered=%d err=%v",
		skipped,
		len(wrong),
		c.checks,
		!c.now.Before(c.deadline),
		len(expired),
		after,
	)
	if c.checks != c.expire || c.now.Before(c.deadline) || len(expired) != 0 || !access.IsProtectionFailure(after) {
		t.Error("expired read returned payload")
	}
	checkDelivery(t, c, func() (int, error) { v, err := lookup("a"); return len(v), err })
}

type ticketID uint64
type ticket struct {
	Tenant string `json:"tenant"`
	key    ticketID
}
type ticketCodec struct{ calls int }

func (c *ticketCodec) Encode(t ticket) (filter.RawAttributes, error) {
	c.calls++
	return filter.RawAttributes{"tenant": t.Tenant}, nil
}
func (c *ticketCodec) Decode(filter.RawAttributes) (ticket, error) { panic("not used by BM25") }

func TestFinalAccess(t *testing.T) {
	for _, mode := range []string{"direct", "pipeline", "wrapper"} {
		t.Run(mode, func(t *testing.T) {
			checkSearchGate(t, mode)
		})
	}
}
func checkSearchGate(t *testing.T, mode string) {
	t.Helper()
	// Arrange
	schema, read, c := binding(t)
	codec := new(ticketCodec)
	idx, e := lexical.NewBM25Index(
		schema,
		lexical.Config[ticket]{SearchFields: []string{"content"}, Codec: codec},
		nil,
		nil,
	)
	ok(t, e)
	ok(
		t,
		idx.Index(
			[]r.Document[ticket]{
				{ID: "a/1", Content: "needle", Meta: ticket{"a", 42}},
				{ID: "b/1", Content: "needle", Meta: ticket{"b", 43}},
			},
		),
	)
	p, e := r.NewExecutionPipelineBuilder[struct{}, ticket, r.NoExecutionMeta]().WithRoot(r.BackendNode[struct{}, ticket, r.NoExecutionMeta]{Backend: idx}).
		Build()
	ok(t, e)
	query := func(b access.Binding) (int, error) {
		q := r.Query[struct{}]{Read: b, Text: "needle", Options: r.RetrieveOptions{TopK: 3}}
		var docs []r.Document[ticket]
		var err error
		if mode == "pipeline" {
			z, callErr := p.Execute(t.Context(), q)
			docs, err = z.Documents(), callErr
		} else {
			result, callErr := idx.Retrieve(t.Context(), q)
			docs, err = result.Documents(), callErr
			if mode == "wrapper" && err == nil {
				docs, err = deliver(t.Context(), b, docs)
			}
		}
		if len(docs) > 0 &&
			(len(docs) != 1 || docs[0].ID != "a/1" || docs[0].Meta.key != 42 || docs[0].Meta.Tenant != "a") {
			t.Fatal("wrong tenant")
		}
		return len(docs), err
	}
	// Act
	missing, denied := query(access.Binding{})
	earlyCalls := codec.calls
	c.now = c.deadline.Add(-1)
	n, e := query(read)
	ok(t, e)
	c.expire, c.checks = c.checks, 0
	c.at = c.deadline
	after, err := query(read)
	// Assert
	if !access.IsProtectionFailure(denied) || missing != 0 || earlyCalls != 0 || n != 1 {
		t.Fatal(denied, missing, earlyCalls, n)
	}
	t.Logf(
		"missing binding codec calls=%d; final gate=%d expired=%t delivered=%d err=%v",
		earlyCalls,
		c.checks,
		!c.now.Before(c.deadline),
		after,
		err,
	)
	if c.checks != c.expire || c.now.Before(c.deadline) || after != 0 || !access.IsProtectionFailure(err) {
		t.Error("expired read returned payload")
	}
	checkDelivery(t, c, func() (int, error) { return query(read) })
}

func deliver(ctx context.Context, read access.Binding, docs []r.Document[ticket]) ([]r.Document[ticket], error) {
	if err := read.Check(ctx); err != nil {
		return nil, err
	}
	return docs, nil
}

func checkDelivery(t *testing.T, c *clock, run func() (int, error)) {
	t.Helper()
	last := c.expire
	c.now, c.at, c.checks = time.Unix(100, 0), time.Unix(111, 0), 0
	n, err := run()
	if n != 0 || !access.IsProtectionFailure(err) || !errors.Is(err, ragy.ErrUnavailable) || c.checks != last {
		t.Fatal("late delivery", n, err)
	}
	c.now, c.expire = time.Unix(100, 0), 0
	gateprofile.Measure(t, &c.checks, &c.delay, run)
}

func TestSimultaneousFailure(t *testing.T) {
	for _, mode := range []string{"expiry", "denial", "deadline"} {
		t.Run(mode, func(t *testing.T) {
			// Arrange
			_, read, c := binding(t)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			denied := errors.New("private denial")
			c.expire, c.at = 1, c.deadline
			c.onCheck = func() error {
				cancel()
				if mode == "denial" {
					return access.UnsupportedCapability(denied)
				}
				return nil
			}
			want, stop := ragy.ErrUnavailable, context.Canceled
			if mode == "denial" {
				want = denied
			}
			if mode == "deadline" {
				stop = context.DeadlineExceeded
				replaced := &changingContext{Context: t.Context()}
				expired, release := context.WithDeadline(t.Context(), time.Unix(1, 0))
				defer release()
				ctx = replaced
				c.onCheck = func() error { replaced.Context = expired; return nil }
			}
			// Act
			out, err := deliver(ctx, read, []r.Document[ticket]{{ID: "a"}})
			// Assert
			if len(out) != 0 || c.checks != 1 || !access.IsProtectionFailure(err) ||
				access.IsUnsupportedCapability(err) ||
				!errors.Is(err, want) ||
				!errors.Is(err, stop) ||
				err.Error() != "read protection failed" {
				t.Fatal("wrong simultaneous failure", err)
			}
		})
	}
}

type changingContext struct{ context.Context }
