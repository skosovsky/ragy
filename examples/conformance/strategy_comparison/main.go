// Command strategy_comparison measures local assessment, one conditional second
// search and named fusion weights on versioned synthetic data. It calls no provider.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/skosovsky/ragy/examples/conformance/internal/task19"
)

const (
	reportMode    = 0o600
	limitation    = " Task 09: one author wrote the dataset, the predicate and the strategies. Web documents are never indexed. The predicate and the dense weight were selected on calibration only."
	holdoutSplit  = "holdout"
	freezeCommand = "freeze"
)

func main() {
	if err := command(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func command(args []string) error {
	flags := flag.NewFlagSet("strategy_comparison", flag.ContinueOnError)
	mode := flags.String("mode", "compare", "calibrate, freeze or compare")
	dataset := flags.String("dataset", "", "dataset directory with corpus.json, splits and required parts")
	splits := flags.String("splits", "", "split to run, or comma-separated splits to freeze")
	revision := flags.String("revision", "", "code revision recorded by freeze")
	output := flags.String("output", "", "JSON report or freeze manifest")
	if err := flags.Parse(args); err != nil {
		return err
	}
	if *dataset == "" || *splits == "" || *output == "" {
		return errors.New("-dataset, -splits and -output are required")
	}
	if *mode == freezeCommand {
		return writeFreeze(*dataset, strings.Split(*splits, ","), *revision, *output)
	}
	in, err := load(*dataset, *splits)
	if err != nil {
		return err
	}
	switch *mode {
	case "calibrate":
		return writeCalibration(in, *output)
	case "compare":
		return compare(in, *dataset, *output)
	}
	return errors.New("unknown mode")
}

func writeCalibration(in task19.Inputs, output string) error {
	if in.Split.Split == holdoutSplit {
		return errors.New("holdout cannot select parameters")
	}
	local, cleanup, err := prepare(in)
	if err != nil {
		return err
	}
	defer cleanup()
	return writeJSON(output, calibrate(in, local))
}

func compare(in task19.Inputs, dataset, output string) error {
	if _, err := task19.CheckFreeze(in); err != nil {
		return err
	}
	local, cleanup, err := prepare(in)
	if err != nil {
		return err
	}
	defer cleanup()
	split, selected := in.Split.Split, frozenParameters()
	task19.RegisterSetup("selected_parameters", selected)
	return task19.Execute(task19.Options{
		CorpusPath: path(dataset, "corpus"), SplitPath: path(dataset, split),
		RequiredPath: path(dataset, "required-"+split), Output: output,
		Strategies: strategies(), Comparisons: comparisons(), Limitation: limitation,
		Run: runner{local: local, parameters: selected}.run,
	})
}

func prepare(in task19.Inputs) (task19.Corpus, func(), error) {
	local := localCorpus(in.Corpus)
	cleanup, setup, err := task19.PrepareDenseTensor(context.Background(), local)
	if err == nil {
		task19.RegisterSetup("local_index_setup", setup)
	}
	return local, cleanup, err
}

func path(dataset, name string) string { return filepath.Join(dataset, name+".json") }

func load(dataset, split string) (task19.Inputs, error) {
	return task19.Load(path(dataset, "corpus"), path(dataset, split), path(dataset, "required-"+split))
}

func writeFreeze(dataset string, splits []string, revision, output string) error {
	inputs := []task19.Inputs{}
	for _, split := range splits {
		in, err := load(dataset, split)
		if err != nil {
			return err
		}
		inputs = append(inputs, in)
	}
	manifest, err := task19.NewFreeze(revision, inputs...)
	if err != nil {
		return err
	}
	return os.WriteFile(output, append(manifest, '\n'), reportMode)
}

func writeJSON(output string, value any) error {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(output, append(data, '\n'), reportMode)
}
