package delivery

import (
	"testing"

	"github.com/skosovsky/ragy/retrieval"
)

func TestExactDedupKey(t *testing.T) {
	// Arrange.
	rs, required := fixture(t, [2]string{"А", "А "})
	// Act.
	report, err := retrieval.CheckDelivery(t.Context(), retrieval.UnrestrictedRead(), rs, options(required, false))
	// Assert.
	if err != nil || report.Groups["page"].State != retrieval.DeliveryConfirmed {
		t.Fatal(err, report.Groups)
	}
}
