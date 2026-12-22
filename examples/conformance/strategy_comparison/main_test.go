package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
)

const clinicDataset = "../datasets/task19-v2"

func TestCalibrationAndProfiles(t *testing.T) {
	// Arrange.
	in, err := load(clinicDataset, "calibration")
	if err != nil {
		t.Fatal(err)
	}
	local, cleanup, err := prepare(in)
	if err != nil {
		t.Fatal(err)
	}
	defer cleanup()
	t.Run("frozen-parameters", func(t *testing.T) {
		// Act.
		got := calibrate(in, local)
		// Assert.
		if got.Selected != frozenParameters() || len(got.Predicate) != 16 || len(got.Weights) != 5 {
			t.Fatalf("selected=%+v frozen=%+v", got.Selected, frozenParameters())
		}
	})
	t.Run("limits", func(t *testing.T) {
		// Act.
		rows, metrics := task19.Evaluate(in, strategies(), runner{local: local, parameters: frozenParameters()}.run)
		// Assert.
		for _, row := range rows {
			checkRow(t, row)
		}
		if metrics[baselineProfile].RetrievalCalls != metrics[assessedProfile].RetrievalCalls {
			t.Fatal("local assessment added a search")
		}
	})
}

func checkRow(t *testing.T, row task19.Row) {
	t.Helper()
	if row.Error != "" || row.RetrievalCalls == 0 || row.RetrievalCalls > 2 || !task19.Compliant(row) ||
		uint64(len(row.Branches)) != row.RetrievalCalls || slices.Contains(row.Branches, webBranch) {
		t.Fatalf("%+v", row)
	}
	assessed := []string{assessedProfile, catalogAssessedProfile, secondProfile, alwaysBothProfile}
	if slices.Contains(assessed, row.Strategy) != (row.SearchState != "") || row.PreparationNanos <= 0 {
		t.Fatalf("%+v", row)
	}
	if row.Strategy == secondProfile && row.RetrievalCalls == 2 && row.Branches[1] != knowledgeBranch {
		t.Fatalf("%+v", row)
	}
}

func TestLocalCorpusExcludesWebDocuments(t *testing.T) {
	// Arrange.
	in, err := load(clinicDataset, "calibration")
	if err != nil {
		t.Fatal(err)
	}
	web := func(d task19.Document) bool { return d.Collection == webBranch }
	// Act.
	local := localCorpus(in.Corpus)
	// Assert.
	if !slices.ContainsFunc(in.Corpus.Documents, web) || slices.ContainsFunc(local.Documents, web) ||
		len(local.Documents) == 0 {
		t.Fatalf("documents=%d", len(local.Documents))
	}
}

func TestCommandProtectsHoldout(t *testing.T) {
	t.Setenv("RAGY_TASK19_FREEZE", "")
	output := filepath.Join(t.TempDir(), "report.json")
	for name, args := range map[string][]string{
		"calibrate": {"-mode", "calibrate", "-dataset", clinicDataset, "-splits", holdoutSplit, "-output", output},
		"no-freeze": {"-mode", "compare", "-dataset", clinicDataset, "-splits", holdoutSplit, "-output", output},
		"mode":      {"-mode", "other", "-dataset", clinicDataset, "-splits", "calibration", "-output", output},
		"arguments": {"-mode", "compare"},
		"revision":  {"-mode", freezeCommand, "-dataset", clinicDataset, "-splits", holdoutSplit, "-output", output},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			err := command(args)
			// Assert.
			if err == nil {
				t.Fatal("accepted")
			}
			if _, statErr := os.Stat(output); !os.IsNotExist(statErr) {
				t.Fatal("rejected command wrote a report")
			}
		})
	}
}
