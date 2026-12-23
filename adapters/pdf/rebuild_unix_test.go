//go:build e2e && (darwin || linux)

package pdf_test

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"testing"
	"time"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	pdfadapter "github.com/skosovsky/ragy/adapters/pdf"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/layout"
	"github.com/skosovsky/ragy/lexical"
	lexicalmanaged "github.com/skosovsky/ragy/lexical/managed"
	"github.com/skosovsky/ragy/lifecycle"
	"github.com/skosovsky/ragy/lifecycle/filestore"
	"github.com/skosovsky/ragy/retrieval"
	"github.com/skosovsky/ragy/source"
)

const layoutTextTarget = "layout-text"

type layoutRecord = lexicalmanaged.Record[sourceMeta]

var errCopyDiffers = errors.New("staged copy differs from the new parse")

// parserProfile is everything that can change parser output. The adapter module
// version stands for the embedded engine and its normalization.
type parserProfile struct {
	Adapter      string
	Python       string
	Requirements string
	Limits       pdfadapter.Limits
}

func (p parserProfile) transformation() string { return "pdf/" + layoutPayloadDigest(p) }

func actualProfile(t *testing.T) parserProfile {
	t.Helper()
	version, err := exec.CommandContext(t.Context(), integrationPython(t), "-VV").Output()
	if err != nil {
		t.Fatal(err)
	}
	requirements, err := os.ReadFile("requirements.txt")
	if err != nil {
		t.Fatal(err)
	}
	return parserProfile{
		Adapter: "adapters/pdf@v0.12.0", Python: string(version), Requirements: string(requirements),
		Limits: parserConfig("").Limits,
	}
}

func TestE2EPDFTransformationCoversEveryParserInput(t *testing.T) {
	// Arrange.
	base := actualProfile(t)
	for name, change := range map[string]func(*parserProfile){
		"engine or normalization": func(p *parserProfile) { p.Adapter = "adapters/pdf@v0.12.1" },
		"interpreter":             func(p *parserProfile) { p.Python = "Python 3.13.0" },
		"dependency":              func(p *parserProfile) { p.Requirements += "\npypdf==7.4.1" },
		"limits":                  func(p *parserProfile) { p.Limits.Pages = 1 },
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			changed := base
			change(&changed)
			// Assert.
			if base.transformation() != actualProfile(t).transformation() ||
				changed.transformation() == base.transformation() {
				t.Fatal("fingerprint is unstable or misses a changed input")
			}
		})
	}
}

// parsedCopy is one parse with the index records and the plan built from it.
type parsedCopy struct {
	plan    lifecycle.Manifest
	records []layoutRecord
}

type copyFixture struct {
	store    lifecycle.Store
	port     *stagedLayoutPort
	executor *lifecycle.Executor[[]layoutRecord]
	schema   filter.Schema
}

// stagedLayoutPort keeps what the target received for the host comparison.
type stagedLayoutPort struct {
	*lexicalmanaged.Adapter[sourceMeta]

	staged map[string][]layoutRecord
}

func (p *stagedLayoutPort) Stage(
	ctx context.Context,
	request lifecycle.StageRequest,
	records []layoutRecord,
) (lifecycle.StageResult, error) {
	p.staged[request.Manifest.ID] = slices.Clone(records)
	return p.Adapter.Stage(ctx, request, records)
}

func newCopyFixture(t *testing.T) copyFixture {
	t.Helper()
	schema, _ := parserScope(t)
	store, err := filestore.New(t.TempDir(), 1<<20)
	if err != nil {
		t.Fatal(err)
	}
	adapter, err := lexicalmanaged.New(lexicalmanaged.Config[sourceMeta]{
		Namespace: "manuals", Target: layoutTextTarget, Store: store, Schema: schema,
		BM25:               lexical.Config[sourceMeta]{SearchFields: []string{"content"}},
		CloneMeta:          func(m sourceMeta) (sourceMeta, error) { return m, nil },
		MaxCachedSnapshots: 2,
	})
	if err != nil {
		t.Fatal(err)
	}
	port := &stagedLayoutPort{Adapter: adapter, staged: map[string][]layoutRecord{}}
	executor, err := lifecycle.NewExecutor(lifecycle.ExecutorConfig[[]layoutRecord]{
		Store:        store,
		Targets:      []lifecycle.Registration[[]layoutRecord]{{Name: layoutTextTarget, Port: port}},
		ClonePayload: func(r []layoutRecord) ([]layoutRecord, error) { return slices.Clone(r), nil },
		ValidatePayload: func(m lifecycle.Manifest, r []layoutRecord) error {
			if layoutPayloadDigest(r) != m.Payload {
				return ragy.ErrInvalidArgument
			}
			return nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	return copyFixture{store: store, port: port, executor: executor, schema: schema}
}

func buildParsedCopy(t *testing.T, profile parserProfile, previous string) parsedCopy {
	t.Helper()
	config := parserConfig(integrationPython(t))
	config.Limits, config.Transformation = profile.Limits, profile.transformation()
	parser, err := pdfadapter.New(config)
	if err != nil {
		t.Fatal(err)
	}
	ref := fixtureReference()
	ref.Transformation = config.Transformation
	parsed, err := parser.Parse(t.Context(), layout.Input{Reference: ref, Data: loadFixture(t)})
	if err != nil {
		t.Fatal(err)
	}
	_, read := parserScope(t)
	projected, err := layout.Project(t.Context(), parsed, layout.ProjectionOptions{
		Read: read,
		ImageText: func(_ context.Context, _ access.Binding, image layout.Image) (source.MappedText, error) {
			text := fmt.Sprintf("diagram on page %d", image.Location.Page.PhysicalIndex)
			return source.DerivedText(text, []source.Locator{image.Location})
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	target := lifecycle.Target{Name: layoutTextTarget, Required: true, State: lifecycle.TargetPending}
	var records []layoutRecord
	for _, item := range projected {
		indexed := item.Location.Reference
		indexed.Artifact, indexed.Representation = item.ID, layoutTextTarget
		records = append(records, layoutRecord{Reference: indexed, Document: retrieval.Document[sourceMeta]{
			ID: item.ID, Content: item.Text.Text(), SourceMapping: item.Text,
			Meta: sourceMeta{
				Organization: "a", Visibility: "public", Artifact: item.Location.Reference.Artifact,
				Revision: ref.Revision, Coverage: string(item.Coverage),
			},
		}})
		target.Artifacts = append(target.Artifacts, lifecycle.Artifact{
			Reference: indexed, Supports: []source.Reference{item.Location.Reference},
		})
	}
	return parsedCopy{records: records, plan: lifecycle.Manifest{
		ID: ref.Transformation, Key: ref.Transformation, Payload: layoutPayloadDigest(records),
		ExpectedPublication: previous, State: lifecycle.Planned, Targets: []lifecycle.Target{target},
		Identity: lifecycle.Identity{
			Namespace: ref.Namespace, Source: ref.Source, Revision: ref.Revision,
			Content: layoutPayloadDigest(loadFixture(t)), Transformation: ref.Transformation,
			Access: ref.AccessFingerprint,
		},
	}}
}

func (f copyFixture) stage(t *testing.T, c parsedCopy) {
	t.Helper()
	if _, err := f.executor.Prepare(t.Context(), c.plan); err != nil {
		t.Fatal(err)
	}
	if _, err := f.executor.Stage(t.Context(), "manuals", c.plan.ID, layoutTextTarget, c.records); err != nil {
		t.Fatal(err)
	}
}

// publishMatching publishes only a staged copy equal to the new parse: count,
// texts, locators and references.
func (f copyFixture) publishMatching(t *testing.T, want parsedCopy, staged []layoutRecord) error {
	t.Helper()
	if layoutPayloadDigest(staged) != layoutPayloadDigest(want.records) {
		return errCopyDiffers
	}
	_, err := f.executor.Publish(t.Context(), "manuals", want.plan.ID)
	return err
}

func (f copyFixture) capture(t *testing.T) access.Publication {
	t.Helper()
	publication, err := lifecycle.CapturePublication(t.Context(), f.store, "manuals", []string{layoutTextTarget})
	if err != nil {
		t.Fatal(err)
	}
	return publication
}

// diagrams returns the transformation of every diagram found in a publication.
func (f copyFixture) diagrams(t *testing.T, publication access.Publication) []string {
	t.Helper()
	_, scope := parserScope(t)
	mandatory, err := scope.Prepare(
		t.Context(), f.schema, filter.Condition{}, access.Capabilities{ScopeProfile: true, PinnedPublication: true},
	)
	if err != nil {
		t.Fatal(err)
	}
	read, err := access.Scoped(access.ScopedConfig{
		Snapshot: scope.Snapshot(), Schema: f.schema, Mandatory: mandatory, Publication: publication,
		Authority: access.AuthorityFunc(func(context.Context, access.Snapshot) error { return nil }),
		Now:       func() time.Time { return time.Unix(100, 0) },
	})
	if err != nil {
		t.Fatal(err)
	}
	found, err := f.port.Retrieve(t.Context(), retrieval.Query[struct{}]{
		Read: read, Text: "diagram", Options: retrieval.RetrieveOptions{TopK: 10},
	})
	if err != nil {
		t.Fatal(err)
	}
	out := []string{}
	for _, d := range found.Documents() {
		out = append(out, d.SourceMapping.Supports()[0].Reference.Transformation)
	}
	return out
}

func TestE2EPDFTransformationChangeRebuildsSeparateCopy(t *testing.T) {
	// Arrange. The published copy was parsed with a one-page limit.
	f := newCopyFixture(t)
	profile := actualProfile(t)
	narrow := profile
	narrow.Limits.Pages = 1
	old := buildParsedCopy(t, narrow, "")
	f.stage(t, old)
	if err := f.publishMatching(t, old, f.port.staged[old.plan.ID]); err != nil {
		t.Fatal(err)
	}
	captured := f.capture(t)
	next := buildParsedCopy(t, profile, old.plan.ID)
	// Act. The changed limit makes the published copy unusable for the new profile.
	same, err := f.executor.CheckReuse(t.Context(), old.plan.Identity, []string{layoutTextTarget})
	if err != nil || !same.CanSkip() {
		t.Fatal("unchanged parse is not reusable", same, err)
	}
	changed, err := f.executor.CheckReuse(t.Context(), next.plan.Identity, []string{layoutTextTarget})
	// Assert.
	if err != nil || changed.CanSkip() || changed.Reason != lifecycle.ReuseChanged {
		t.Fatal("changed parser profile was skipped", changed, err)
	}
	assertParserRejectsOtherTransformation(t, narrow, next.plan.Identity.Transformation)
	// Act. A staged copy is invisible, and a copy of the old parse is not published.
	f.stage(t, next)
	mismatch := f.publishMatching(t, next, f.port.staged[old.plan.ID])
	// Assert.
	if !errors.Is(mismatch, errCopyDiffers) || len(old.records) >= len(next.records) {
		t.Fatal("old parse passed for the new profile", mismatch)
	}
	if got := f.diagrams(t, f.capture(t)); !slices.Equal(got, []string{old.plan.ID}) {
		t.Fatal("readers moved before the comparison", got)
	}
	// Act.
	if err = f.publishMatching(t, next, f.port.staged[next.plan.ID]); err != nil {
		t.Fatal(err)
	}
	// Assert. New readers see both pages, the captured reader keeps the old copy.
	if got := f.diagrams(t, f.capture(t)); !slices.Equal(got, []string{next.plan.ID, next.plan.ID}) {
		t.Fatal("new copy is not active", got)
	}
	if got := f.diagrams(t, captured); !slices.Equal(got, []string{old.plan.ID}) {
		t.Fatal("captured reader lost its copy", got)
	}
}

func assertParserRejectsOtherTransformation(t *testing.T, profile parserProfile, other string) {
	t.Helper()
	config := parserConfig(integrationPython(t))
	config.Limits, config.Transformation = profile.Limits, profile.transformation()
	parser, err := pdfadapter.New(config)
	if err != nil {
		t.Fatal(err)
	}
	ref := fixtureReference()
	ref.Transformation = other
	document, err := parser.Parse(t.Context(), layout.Input{Reference: ref, Data: loadFixture(t)})
	if !errors.Is(err, ragy.ErrInvalidArgument) || len(document.Pages) != 0 {
		t.Fatal("parser accepted another transformation", err)
	}
}
