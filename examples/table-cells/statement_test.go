package tablecells

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/evidence"
	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/source"
)

const october = "October 2026"

func referenceAnswer() answer {
	return answer{Row: "wages:oct:r3", PayrollImpact: -2000, ProfitDelta: 3000}
}

// observed counts everything that crosses the borders of the host.
type observed struct {
	granted   []question
	loaded    []source.Reference
	records   []evidence.Record
	bodies    []string
	published []answer
}

type grant struct {
	organization string
	revision     string
	check        func() error
	pinned       []access.TargetRevision // more revisions in the same publication
}

// calculateProfit is the application formula: plan minus actual for payroll and
// the full difference of all lines for profit.
func calculateProfit(amounts []amount) (answer, error) {
	var out answer
	for _, a := range amounts {
		income := a.Article == "Sales" || a.Article == "Refunds"
		change := a.Kopecks
		if income == (a.Measure == "Plan") {
			change = -change
		}
		out.ProfitDelta += change
		if a.Article == "Payroll" {
			out.PayrollImpact += change
			if a.Measure == "Actual" {
				out.Row = a.ID
			}
		}
	}
	return out, nil
}

func statementFixture(t *testing.T, g grant, proposed answer) (*statementHost, *observed) {
	t.Helper()
	seen := &observed{}
	store := &statementStore{
		cells:  map[source.Reference]storedCell{},
		onLoad: func(ref source.Reference) { seen.loaded = append(seen.loaded, ref) },
	}
	for _, revision := range []string{"r2", "r3"} {
		if err := store.add("org-a", "B", parsedStatement(t, revision)); err != nil {
			t.Fatal(err)
		}
	}
	if err := store.add("org-b", "B", foreignStatement(t)); err != nil {
		t.Fatal(err)
	}
	// A sibling branch of the same organization is stored but not published here.
	if err := store.add("org-a", "A", changedStatement(t, "branch-b", "branch-a")); err != nil {
		t.Fatal(err)
	}
	host, err := newStatementHost(store)
	if err != nil {
		t.Fatal(err)
	}
	host.authorize = func(_ context.Context, q question) (access.Binding, error) {
		seen.granted = append(seen.granted, q)
		return grantBinding(t, g, q.Period), nil
	}
	host.record = func(r evidence.Record) { seen.records = append(seen.records, r) }
	host.propose = func(_ context.Context, body string) (answer, error) {
		seen.bodies = append(seen.bodies, body)
		return proposed, nil
	}
	host.calculate = calculateProfit
	host.publish = func(a answer) error { seen.published = append(seen.published, a); return nil }
	return host, seen
}

// foreignStatement is a branch with the same name in another organization.
func foreignStatement(t *testing.T) layout.Document {
	t.Helper()
	return changedStatement(t, "org-a", "org-b", `"22000"`, `"77000"`)
}

func changedStatement(t *testing.T, replacements ...string) layout.Document {
	t.Helper()
	data, err := os.ReadFile("testdata/statement-r3.json")
	if err != nil {
		t.Fatal(err)
	}
	var document layout.Document
	changed := strings.NewReplacer(replacements...).Replace(string(data))
	if err = json.Unmarshal([]byte(changed), &document); err != nil {
		t.Fatal(err)
	}
	return document
}

func grantBinding(t *testing.T, g grant, period string) access.Binding {
	t.Helper()
	schema, err := cellSchema()
	if err != nil {
		t.Fatal(err)
	}
	mandatory, err := periodCondition(schema, g.organization, period)
	if err != nil {
		t.Fatal(err)
	}
	ref := parsedStatement(t, "r3").Reference
	ref.Revision, ref.AccessFingerprint = g.revision, g.organization
	ref.Source = g.organization + "/branch-b"
	publication, err := access.PinPublication(
		"statements-"+g.revision, append([]access.TargetRevision{targetRevision(ref)}, g.pinned...),
	)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Unix(1000, 0)
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot: access.Snapshot{
			Identity: "reader/" + g.organization, PolicyEpoch: 1, IssuedAt: now, ExpiresAt: now.Add(time.Minute),
		},
		Mandatory: mandatory, Schema: schema, Publication: publication, Now: func() time.Time { return now },
		Authority: access.AuthorityFunc(func(context.Context, access.Snapshot) error {
			if g.check != nil {
				return g.check()
			}
			return nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	return read
}

func TestQuestionWithoutPeriodReadsNothing(t *testing.T) {
	// Arrange.
	host, seen := statementFixture(t, grant{organization: "org-a", revision: "r3"}, referenceAnswer())
	// Act.
	clarification, err := host.ask(t.Context(), question{Branch: "B"})
	// Assert.
	if err != nil || clarification == "" ||
		len(seen.granted)+len(seen.loaded)+len(seen.bodies)+len(seen.published) != 0 {
		t.Fatalf("%q, %+v, %v", clarification, seen, err)
	}
	// Act: the reader names the month, and the host asks for a new permission.
	clarification, err = host.ask(t.Context(), question{Branch: "B", Period: october})
	// Assert.
	if err != nil || clarification != "" || !slices.Equal(seen.granted, []question{{Branch: "B", Period: october}}) ||
		!slices.Equal(seen.published, []answer{referenceAnswer()}) {
		t.Fatalf("%q, %+v, %v", clarification, seen.published, err)
	}
	assertOnlyOctober(t, host.store, seen)
}

// Cells of another period, revision or organization are neither loaded, recorded
// nor delivered.
func assertOnlyOctober(t *testing.T, store *statementStore, seen *observed) {
	t.Helper()
	for _, ref := range seen.loaded {
		cell := store.cells[ref]
		if ref.Revision != "r3" || cell.access.Organization != "org-a" ||
			cell.access.Period != october && cell.access.Period != allPeriods {
			t.Fatalf("loaded %+v of %+v", ref, cell.access)
		}
	}
	if len(seen.records) != 1 || len(seen.bodies) != 1 {
		t.Fatalf("%d records, %d bodies", len(seen.records), len(seen.bodies))
	}
	snapshot, err := seen.records[0].Snapshot()
	if err != nil || len(snapshot.Stages) != 1 || len(snapshot.Stages[0].Hits) != 9 {
		t.Fatal("evidence record is incomplete", err)
	}
	encoded, err := json.Marshal(seen.records[0])
	if err != nil {
		t.Fatal(err)
	}
	for _, private := range []string{"September", "91000", "-450", "21000", "77000", "org-b"} {
		if strings.Contains(seen.bodies[0], private) || strings.Contains(string(encoded), private) {
			t.Fatalf("foreign %q left the host", private)
		}
	}
	if !strings.Contains(seen.bodies[0], "| October 2026 | Actual | Payroll | 22000") {
		t.Fatal(seen.bodies[0])
	}
}

func TestPinnedRevisionDecidesFigures(t *testing.T) {
	for revision, want := range map[string]answer{
		"r2": {Row: "wages:oct:r2", PayrollImpact: -1000, ProfitDelta: 4000},
		"r3": referenceAnswer(),
	} {
		t.Run(revision, func(t *testing.T) {
			// Arrange.
			host, seen := statementFixture(t, grant{organization: "org-a", revision: revision}, want)
			// Act.
			_, err := host.ask(t.Context(), question{Branch: "B", Period: october})
			// Assert.
			if err != nil || !slices.Equal(seen.published, []answer{want}) {
				t.Fatal(seen.published, err)
			}
		})
	}
}

func TestNegativeAmountsKeepTheirSign(t *testing.T) {
	// Arrange. September becomes complete: refunds are -300 by plan and -450 in fact.
	want := answer{Row: "wages:sep:r3", PayrollImpact: 0, ProfitDelta: 850}
	host, seen := statementFixture(t, grant{organization: "org-a", revision: "r3"}, want)
	document := parsedStatement(t, "r3")
	for i, cell := range document.Pages[0].Cells {
		if cell.Text == "" {
			document.Pages[0].Cells[i].Text = "5000"
		}
	}
	host.store.statements = nil
	if err := host.store.add("org-a", "B", document); err != nil {
		t.Fatal(err)
	}
	// Act.
	_, err := host.ask(t.Context(), question{Branch: "B", Period: "September 2026"})
	// Assert.
	if err != nil || !slices.Equal(seen.published, []answer{want}) {
		t.Fatal(seen.published, err)
	}
}

func TestBlankAmountAsksInsteadOfZero(t *testing.T) {
	// Arrange.
	host, seen := statementFixture(t, grant{organization: "org-a", revision: "r3"}, referenceAnswer())
	for period, want := range map[string]string{"September 2026": "Rent, Actual", "November 2026": "November 2026"} {
		// Act.
		clarification, err := host.ask(t.Context(), question{Branch: "B", Period: period})
		// Assert.
		if err != nil || !strings.Contains(clarification, want) || len(seen.bodies)+len(seen.published) != 0 {
			t.Fatalf("%s: %q, %v", period, clarification, err)
		}
	}
}

// The mandatory filter alone keeps another month closed, even by exact address.
func TestOtherPeriodIsRefusedBeforeLoading(t *testing.T) {
	// Arrange.
	g := grant{organization: "org-a", revision: "r3"}
	host, seen := statementFixture(t, g, referenceAnswer())
	september := host.store.statements[1].Values[0]
	// Act.
	_, err := host.resolver.Resolve(t.Context(), layout.ResolveRequest{
		Read: grantBinding(t, g, october), Locations: []source.Locator{september.Location},
	})
	// Assert.
	if september.Period != "September 2026" || !errors.Is(err, ragy.ErrUnavailable) || len(seen.loaded) != 0 {
		t.Fatal(seen.loaded, err)
	}
}

func TestRevokedReaderLearnsNothingAboutPeriods(t *testing.T) {
	// Arrange.
	g := grant{organization: "org-a", revision: "r3", check: func() error { return ragy.ErrUnavailable }}
	host, _ := statementFixture(t, g, referenceAnswer())
	// Act.
	clarification, err := host.ask(t.Context(), question{Branch: "B", Period: "November 2026"})
	// Assert.
	if clarification != "" || !access.IsProtectionFailure(err) {
		t.Fatal(clarification, err)
	}
}

func TestRevocationWhileFiguresAreCalculated(t *testing.T) {
	// Arrange. The right ends after the request is ready and before it is sent.
	revoked := false
	host, seen := statementFixture(t, grant{organization: "org-a", revision: "r3", check: func() error {
		if revoked {
			return ragy.ErrUnavailable
		}
		return nil
	}}, referenceAnswer())
	host.calculate = func(amounts []amount) (answer, error) {
		revoked = true
		return calculateProfit(amounts)
	}
	// Act.
	_, err := host.ask(t.Context(), question{Branch: "B", Period: october})
	// Assert.
	if !access.IsProtectionFailure(err) || len(seen.bodies)+len(seen.records)+len(seen.published) != 0 {
		t.Fatal(seen.bodies, err)
	}
}

func TestRepeatedArticleHasNoUniqueSource(t *testing.T) {
	// Arrange.
	host, seen := statementFixture(t, grant{organization: "org-a", revision: "r3"}, referenceAnswer())
	document := parsedStatement(t, "r3")
	for i, cell := range document.Pages[0].Cells {
		if cell.Text == "Rent" {
			document.Pages[0].Cells[i].Text = "Payroll"
		}
	}
	host.store.statements = nil
	if err := host.store.add("org-a", "B", document); err != nil {
		t.Fatal(err)
	}
	// Act.
	_, err := host.ask(t.Context(), question{Branch: "B", Period: october})
	// Assert.
	if !errors.Is(err, errTable) || len(seen.bodies)+len(seen.published) != 0 {
		t.Fatal(seen.published, err)
	}
}

func TestForeignBranchIsRefusedBeforeLoading(t *testing.T) {
	foreignRef := foreignStatement(t).Reference
	for name, pinned := range map[string][]access.TargetRevision{
		"own publication":    nil,
		"shared publication": {targetRevision(foreignRef)},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange. The reader of org-a gets the exact cell addresses of org-b.
			g := grant{organization: "org-a", revision: "r3", pinned: pinned}
			host, seen := statementFixture(t, g, referenceAnswer())
			foreign := host.store.statements[2]
			locations := []source.Locator{foreign.Units, foreign.Values[7].Location}
			// Act.
			resolved, err := host.resolver.Resolve(t.Context(), layout.ResolveRequest{
				Read: grantBinding(t, g, october), Locations: locations,
			})
			// Assert.
			if foreign.Organization != "org-b" || !errors.Is(err, ragy.ErrUnavailable) || resolved != nil ||
				len(seen.loaded) != 0 {
				t.Fatal(resolved, seen.loaded, err)
			}
			// Act: two same-named branches or an unpublished one give no answer.
			branch := "A"
			if pinned != nil {
				branch = "B"
			}
			_, err = host.ask(t.Context(), question{Branch: branch, Period: october})
			// Assert.
			if !errors.Is(err, errTable) || len(seen.loaded)+len(seen.published) != 0 {
				t.Fatal(err)
			}
		})
	}
}

func TestRevocationWhileTheModelAnswers(t *testing.T) {
	// Arrange.
	revoked := false
	host, seen := statementFixture(t, grant{organization: "org-a", revision: "r3", check: func() error {
		if revoked {
			return ragy.ErrUnavailable
		}
		return nil
	}}, referenceAnswer())
	host.propose = func(context.Context, string) (answer, error) {
		revoked = true
		return referenceAnswer(), nil
	}
	// Act.
	_, err := host.ask(t.Context(), question{Branch: "B", Period: october})
	// Assert.
	if !access.IsProtectionFailure(err) || len(seen.published) != 0 {
		t.Fatal(seen.published, err)
	}
}

func TestRevocationDuringTheRunPublishesNothing(t *testing.T) {
	// Arrange. Count the checks of one successful run.
	calls, stopAt := 0, 0
	g := grant{organization: "org-a", revision: "r3", check: func() error {
		calls++
		if stopAt > 0 && calls >= stopAt {
			return ragy.ErrUnavailable
		}
		return nil
	}}
	host, seen := statementFixture(t, g, referenceAnswer())
	if _, err := host.ask(t.Context(), question{Branch: "B", Period: october}); err != nil || len(seen.published) != 1 {
		t.Fatal(seen.published, err)
	}
	total := calls
	// A run has about two thousand checks: take the first and last ones and a
	// sample between them.
	const edge, step = 20, 61
	for stopAt = 1; stopAt <= total; stopAt++ {
		if stopAt > edge && stopAt <= total-edge && stopAt%step != 0 {
			continue
		}
		calls, seen.published = 0, nil
		// Act.
		_, err := host.ask(t.Context(), question{Branch: "B", Period: october})
		// Assert.
		if !access.IsProtectionFailure(err) || len(seen.published) != 0 {
			t.Fatalf("check %d of %d: %d published, %v", stopAt, total, len(seen.published), err)
		}
	}
}

func TestDamagedRequestIsNotSent(t *testing.T) {
	for name, damage := range map[string]func([]string) []string{
		"row removed":     func(rows []string) []string { return rows[:len(rows)-1] },
		"units removed":   func(rows []string) []string { return rows[1:] },
		"amount changed":  func(rows []string) []string { rows[4] = strings.Replace(rows[4], "22000", "12000", 1); return rows },
		"other revision":  func(rows []string) []string { rows[4] = strings.Replace(rows[4], "22000", "21000", 1); return rows },
		"rows reordered":  func(rows []string) []string { rows[1], rows[4] = rows[4], rows[1]; return rows },
		"everything lost": func([]string) []string { return nil },
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange.
			host, seen := statementFixture(t, grant{organization: "org-a", revision: "r3"}, referenceAnswer())
			encode := host.encode
			host.encode = func(ctx context.Context, id string, rows []string) (string, error) {
				return encode(ctx, id, damage(slices.Clone(rows)))
			}
			// Act.
			_, err := host.ask(t.Context(), question{Branch: "B", Period: october})
			// Assert.
			if err == nil || len(seen.bodies)+len(seen.published) != 0 {
				t.Fatal("damaged request was sent", err)
			}
		})
	}
}

// handoff is the fixture for the guardy and evaly owners. This test keeps it equal
// to what the host really delivers and publishes.
type handoff struct {
	Schema   string `json:"schema"`
	Unit     string `json:"unit"`
	Question struct {
		Branch string `json:"branch"`
		Period string `json:"period"`
		Text   string `json:"text"`
	} `json:"question"`
	Figures  map[string]int64 `json:"figures"`
	Evidence struct {
		ID       string `json:"id"`
		Source   string `json:"source"`
		Revision string `json:"revision"`
		Artifact string `json:"artifact"`
		Table    string `json:"table"`
		Row      int    `json:"row"`
		Column   int    `json:"column"`
		Text     string `json:"text"`
	} `json:"evidence"`
	DeliveredIDs []string `json:"delivered_ids"`
	Cases        []struct {
		Name         string `json:"name"`
		Answer       answer `json:"answer"`
		Action       string `json:"action"`
		Publications int    `json:"publications"`
	} `json:"cases"`
}

func readHandoff(t *testing.T) handoff {
	t.Helper()
	data, err := os.ReadFile("testdata/handoff.json")
	if err != nil {
		t.Fatal(err)
	}
	var fixture handoff
	decoder := json.NewDecoder(strings.NewReader(string(data)))
	decoder.DisallowUnknownFields()
	if err = decoder.Decode(&fixture); err != nil {
		t.Fatal(err)
	}
	return fixture
}

func TestHandoffCasesDecidePublication(t *testing.T) {
	fixture := readHandoff(t)
	total := 0
	for _, tc := range fixture.Cases {
		t.Run(tc.Name, func(t *testing.T) {
			// Arrange.
			host, seen := statementFixture(
				t,
				grant{organization: "org-a", revision: fixture.Evidence.Revision},
				tc.Answer,
			)
			// Act.
			_, err := host.ask(t.Context(), question{Branch: fixture.Question.Branch, Period: fixture.Question.Period})
			// Assert.
			if blocked := errors.Is(err, errAnswer); blocked != (tc.Action == "block") || !blocked && err != nil ||
				len(seen.published) != tc.Publications || len(seen.bodies) != 1 {
				t.Fatalf("%d published, %v", len(seen.published), err)
			}
			total += len(seen.published)
			assertHandoffEvidence(t, fixture, host.store, seen.bodies[0])
		})
	}
	if total != 1 || len(fixture.Cases) != 7 {
		t.Fatalf("%d publications in %d cases", total, len(fixture.Cases))
	}
}

func assertHandoffEvidence(t *testing.T, fixture handoff, store *statementStore, body string) {
	t.Helper()
	var sent requestBody
	if err := json.Unmarshal([]byte(body), &sent); err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, row := range sent.Rows[1:] {
		id, _, _ := strings.Cut(row, partSeparator)
		ids = append(ids, id)
	}
	if !slices.Equal(ids, fixture.DeliveredIDs) || !slices.Contains(sent.Rows, fixture.Evidence.Text) {
		t.Fatalf("delivered %q", sent.Rows)
	}
	assertHandoffFigures(t, fixture, sent.Rows)
	want := fixture.Evidence
	for _, s := range store.statements {
		for _, v := range s.Values {
			at := v.Location
			if at.Reference.Source == want.Source && at.Reference.Revision == want.Revision &&
				at.Reference.Artifact == want.Artifact && at.Cell.Table == want.Table &&
				at.Cell.Row == want.Row && at.Cell.Column == want.Column && v.Text == "22000" {
				return
			}
		}
	}
	t.Fatal("handoff evidence does not address the amount")
}

// The figures are the delivered amounts, and the reference answer follows from them
// by the formula in README.
func assertHandoffFigures(t *testing.T, fixture handoff, rows []string) {
	t.Helper()
	figures := fixture.Figures
	names := map[string]string{
		"plan_sales": "sales-plan:oct:r3", "sales": "sales:oct:r3",
		"plan_payroll": "wages-plan:oct:r3", "payroll": "wages:oct:r3",
	}
	if len(figures) != len(names) || !strings.HasSuffix(rows[0], "amounts in "+fixture.Unit+"s") {
		t.Fatalf("figures %v, unit %q", figures, fixture.Unit)
	}
	for name, id := range names {
		delivered := slices.ContainsFunc(rows, func(row string) bool {
			return strings.HasPrefix(row, id+partSeparator) &&
				strings.HasSuffix(row, partSeparator+strconv.FormatInt(figures[name], 10))
		})
		if !delivered {
			t.Fatalf("%s differs from the delivered row %s", name, id)
		}
	}
	impact := figures["plan_payroll"] - figures["payroll"]
	want := answer{
		Row: fixture.Evidence.ID, PayrollImpact: impact, ProfitDelta: figures["sales"] - figures["plan_sales"] + impact,
	}
	if fixture.Cases[0].Name != "reference" || fixture.Cases[0].Answer != want {
		t.Fatalf("reference answer %+v, want %+v", fixture.Cases[0].Answer, want)
	}
}
