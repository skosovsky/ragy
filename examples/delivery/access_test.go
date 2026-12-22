package delivery

import (
	"context"
	"io"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/retrieval"
)

func TestLastReceiverGate(t *testing.T) {
	for _, scenario := range []string{"cancel", "expire", "revoke"} {
		t.Run(scenario, func(t *testing.T) {
			// Arrange. Calibrate on precisely the same delivery, including decoding.
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			rs, required := fixture(t, [2]string{"Тариф &", "Исключение"})
			o := options(required, false)
			search := func(context.Context) (retrieval.ResultSet[metadata], error) { return rs, nil }
			received, calls, interrupt := 0, 0, -1
			sink := func(io.Reader) error { received++; return nil }
			now := time.Unix(1000, 0)
			deadline := now.Add(time.Second)
			authority := access.AuthorityFunc(func(context.Context, access.Snapshot) error {
				calls++
				if calls == interrupt {
					switch scenario {
					case "cancel":
						cancel()
					case "expire":
						now = deadline
					case "revoke":
						return ragy.ErrUnavailable
					}
				}
				return nil
			})
			read := scoped(t, &now, authority)
			if _, err := send(ctx, read, search, o, sink); err != nil || received != 1 {
				t.Fatal(received, err)
			}
			interrupt, calls, received = calls, 0, 0
			// Act.
			_, err := send(ctx, read, search, o, sink)
			// Assert.
			if !access.IsProtectionFailure(err) || calls != interrupt || received != 0 {
				t.Fatal(calls, interrupt, received, err)
			}
		})
	}
}

func scoped(t *testing.T, now *time.Time, authority access.Authority) access.Binding {
	t.Helper()
	fields := filter.NewSchema()
	page, err := fields.String("page")
	if err != nil {
		t.Fatal(err)
	}
	schema, err := fields.Build()
	if err != nil {
		t.Fatal(err)
	}
	b, err := filter.NewBuilder(schema)
	if err != nil {
		t.Fatal(err)
	}
	cond, err := filter.Eq(b, page, "page").Build()
	if err != nil {
		t.Fatal(err)
	}
	read, err := access.Scoped(access.ScopedConfig{
		Schema: schema, Mandatory: cond, Publication: access.CurrentPublication(),
		Snapshot: access.Snapshot{Identity: "local", PolicyEpoch: 1, IssuedAt: *now, ExpiresAt: now.Add(time.Second)},
		Now:      func() time.Time { return *now }, Authority: authority,
	})
	if err != nil {
		t.Fatal(err)
	}
	return read
}
