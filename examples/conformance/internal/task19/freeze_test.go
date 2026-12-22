package task19

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func frozenInputs(t *testing.T) (Inputs, Inputs) {
	t.Helper()
	base := datasets + "task19/"
	dev, err := Load(base+"corpus.json", base+"dev.json", base+"required-dev.json")
	if err != nil {
		t.Fatal(err)
	}
	holdout, err := Load(base+"corpus.json", base+"holdout.json", base+"required-holdout.json")
	if err != nil {
		t.Fatal(err)
	}
	return dev, holdout
}

func TestFreezeRejectsEveryChangedInput(t *testing.T) {
	// Arrange.
	dev, holdout := frozenInputs(t)
	manifest, err := NewFreeze("test", dev, holdout)
	if err != nil {
		t.Fatal(err)
	}
	const file = "examples/conformance/internal/task19/data.go"
	for name, change := range map[string]func(*Freeze, *Inputs){
		"code":       func(f *Freeze, _ *Inputs) { f.Files[file] = strings.Repeat("f", digestLength) },
		"new-file":   func(f *Freeze, _ *Inputs) { delete(f.Files, file) },
		"stray-file": func(f *Freeze, _ *Inputs) { f.Files["../outside"] = strings.Repeat("0", digestLength) },
		"policy":     func(f *Freeze, _ *Inputs) { f.Configuration = json.RawMessage(`{"top_k":4}`) },
		"schema":     func(f *Freeze, _ *Inputs) { f.Schema = "task19-freeze/v1" },
		"revision":   func(f *Freeze, _ *Inputs) { f.CodeRevision = "" },
		"no-split":   func(f *Freeze, in *Inputs) { delete(f.Splits, in.Split.Split) },
		"corpus":     func(_ *Freeze, in *Inputs) { in.raw[0] = append(bytes.Clone(in.raw[0]), ' ') },
		"split":      func(_ *Freeze, in *Inputs) { in.raw[1] = append(bytes.Clone(in.raw[1]), ' ') },
		"annotation": func(_ *Freeze, in *Inputs) { in.raw[2] = append(bytes.Clone(in.raw[2]), ' ') },
		"other-split": func(f *Freeze, _ *Inputs) {
			f.Splits["dev"], f.Splits["holdout"] = f.Splits["holdout"], f.Splits["dev"]
		},
	} {
		for _, in := range []Inputs{dev, holdout} {
			t.Run(name+"/"+in.Split.Split, func(t *testing.T) {
				var f Freeze
				if err := json.Unmarshal(manifest, &f); err != nil {
					t.Fatal(err)
				}
				change(&f, &in)
				changed, err := json.Marshal(f)
				if err != nil {
					t.Fatal(err)
				}
				// Act.
				err = VerifyFreeze(changed, in)
				// Assert.
				if err == nil {
					t.Fatal("changed input accepted")
				}
			})
		}
	}
	for _, in := range []Inputs{dev, holdout} {
		if err := VerifyFreeze(manifest, in); err != nil {
			t.Fatalf("unchanged %s rejected: %v", in.Split.Split, err)
		}
	}
}

func TestHoldoutRequiresFreezeBeforeAnySearch(t *testing.T) {
	// Arrange.
	t.Setenv("RAGY_TASK19_FREEZE", "")
	base := datasets + "task19/"
	calls := 0
	// Act.
	err := Execute(Options{
		CorpusPath:   base + "corpus.json",
		SplitPath:    base + "holdout.json",
		RequiredPath: base + "required-holdout.json",
		Output:       t.TempDir() + "/report.json",
		Strategies:   []string{"baseline"},
		Run:          countingRun(&calls),
	})
	// Assert.
	if err == nil || calls != 0 {
		t.Fatalf("err=%v calls=%d", err, calls)
	}
}

func TestFreezePinsCommandsWithoutTests(t *testing.T) {
	// Act.
	files, err := frozenFiles()
	// Assert.
	if err != nil {
		t.Fatal(err)
	}
	pinned := map[string]int{}
	for path := range files {
		pinned[path[:strings.LastIndex(path, "/")]]++
		if strings.HasSuffix(path, "_test.go") {
			t.Fatalf("test file pinned: %s", path)
		}
	}
	// The literal list keeps the test independent of the inventory it checks.
	for _, dir := range []string{
		"examples/conformance/recipe_comparison", "examples/conformance/graph_comparison",
		"examples/conformance/tensor_comparison", "examples/conformance/strategy_comparison",
		"examples/conformance/internal/task19",
	} {
		if pinned[dir] == 0 {
			t.Fatalf("directory is not pinned: %s", dir)
		}
	}
}
