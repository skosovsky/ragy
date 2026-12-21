package pgvector_test

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"
)

func TestHostRetryDecision(t *testing.T) {
	for _, tc := range []struct {
		name     string
		eligible int
		gain     bool
		cost     time.Duration
		want     int
	}{
		{"measured", 20, true, time.Millisecond, 2},
		{"small", 2, true, time.Millisecond, 1},
		{"unknown", -1, true, time.Millisecond, 1},
		{"no-gain", 20, false, time.Millisecond, 1},
		{"over-budget", 20, true, time.Second, 1},
		{"unknown-cost", 20, true, 0, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			calls := 0
			fetch := func(_ context.Context, exact bool) ([]string, error) {
				calls++
				if exact {
					return []string{"1", "2", "3"}, nil
				}
				return []string{"1", "2"}, nil
			}
			// Act.
			ids, err := searchPage(ctx, 3, tc.eligible, tc.gain, tc.cost, fetch)
			// Assert.
			if err != nil || calls != tc.want || len(ids) != tc.want+1 {
				t.Fatalf("calls=%d ids=%v err=%v", calls, ids, err)
			}
		})
	}
}

// The host keeps one read snapshot, filter, threshold and K in fetch.
// Only the execution plan changes. Unknown eligible counts are negative.
func searchPage(
	ctx context.Context,
	k, eligible int,
	measuredGain bool,
	exactP95 time.Duration,
	fetch func(context.Context, bool) ([]string, error),
) ([]string, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	ids, err := fetch(ctx, false)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	deadline, bounded := ctx.Deadline()
	if !measuredGain || eligible < k || len(ids) >= k || !bounded || exactP95 <= 0 || time.Until(deadline) <= exactP95 {
		return ids, nil
	}
	ids, err = fetch(ctx, true)
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return ids, nil
}

func Example() {
	// The host already knows the eligible count in this snapshot.
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	fetch := func(_ context.Context, exact bool) ([]string, error) {
		if exact {
			return []string{"a", "b", "c"}, nil
		}
		return []string{"b"}, nil
	}
	ids, err := searchPage(ctx, 3, 8, true, time.Millisecond, fetch)
	fmt.Println(ids, err)
	// Output: [a b c] <nil>
}

func TestHostRetryBoundaries(t *testing.T) {
	errFetch := errors.New("fetch failed")
	for _, tc := range []struct {
		name      string
		wantCalls int
		wantErr   error
	}{
		{"full", 1, nil}, {"unbounded", 1, nil}, {"expired", 0, context.DeadlineExceeded},
		{"cancel-ann", 1, context.Canceled}, {"cancel-exact", 2, context.Canceled},
		{"error-ann", 1, errFetch}, {"error-exact", 2, errFetch},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Arrange.
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			if tc.name == "unbounded" {
				ctx = context.Background()
			}
			if tc.name == "expired" {
				expired, stop := context.WithTimeout(ctx, -time.Second)
				defer stop()
				ctx = expired
			}
			calls := 0
			fetch := func(_ context.Context, exact bool) ([]string, error) {
				calls++
				phase := "ann"
				if exact {
					phase = "exact"
				}
				switch tc.name {
				case "full":
					return []string{"a", "b"}, nil
				case "cancel-" + phase:
					cancel()
				case "error-" + phase:
					return []string{"partial"}, errFetch
				}
				return []string{"a"}, nil
			}
			// Act.
			ids, err := searchPage(ctx, 2, 3, true, time.Millisecond, fetch)
			// Assert.
			if calls != tc.wantCalls || !errors.Is(err, tc.wantErr) || (err != nil && ids != nil) {
				t.Fatal(calls, ids, err)
			}
		})
	}
}
