// Package gateprofile measures synchronous authorization callbacks in test fixtures.
package gateprofile

import (
	"slices"
	"testing"
	"time"
)

// Measure uses fixed logical clocks for both samples. Only the simulated
// authority incurs wall-clock delay. Neither timing nor count is a performance SLA.
func Measure(t *testing.T, calls *int, delay *time.Duration, run func() (int, error)) {
	t.Helper()
	const sampleCount = 40
	last := *calls
	defer func() { *delay = 0 }()
	for _, latency := range []time.Duration{0, time.Millisecond} {
		*delay = latency
		samples := make([]time.Duration, sampleCount)
		for i := range samples {
			*calls = 0
			start := time.Now()
			got, err := run()
			samples[i] = time.Since(start)
			if err != nil || got != 1 || *calls != last || last == 0 {
				t.Fatal("profile drift", got, err, *calls, last)
			}
		}
		slices.Sort(samples)
		t.Logf("callback delay=%s calls=%d n=%d p95=%s", latency, last, len(samples), samples[sampleCount*95/100-1])
	}
}
