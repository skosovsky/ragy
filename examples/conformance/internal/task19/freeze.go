package task19

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"time"
)

const freezeSchema = "task19-freeze/v2"

const digestLength = 64

// frozenDirs lists every command and helper that can change a result. Test files
// are not pinned because the commands do not compile them.
//
//nolint:gochecknoglobals // Fixed inventory shared by creation and verification.
var frozenDirs = []string{
	"examples/conformance/recipe_comparison",
	"examples/conformance/graph_comparison",
	"examples/conformance/tensor_comparison",
	"examples/conformance/strategy_comparison",
	"examples/conformance/internal/task19",
}

// FrozenSplit pins one question set together with its mandatory parts.
type FrozenSplit struct {
	SplitSHA256    string `json:"split_sha256"`
	RequiredSHA256 string `json:"required_sha256"`
}

// Freeze pins the reviewed consumer files, policy and every dataset before a holdout run.
type Freeze struct {
	Schema        string                 `json:"schema"`
	CodeRevision  string                 `json:"code_revision"`
	Files         map[string]string      `json:"files"`
	Configuration json.RawMessage        `json:"configuration"`
	CorpusSHA256  string                 `json:"corpus_sha256"`
	Splits        map[string]FrozenSplit `json:"splits"`
	Created       string                 `json:"created"`
}

// NewFreeze describes the current checkout. The host stores the bytes before the run.
func NewFreeze(revision string, inputs ...Inputs) ([]byte, error) {
	if revision == "" || len(inputs) == 0 {
		return nil, errors.New("freeze needs a revision and inputs")
	}
	files, err := frozenFiles()
	if err != nil {
		return nil, err
	}
	policy, err := json.Marshal(Policy())
	if err != nil {
		return nil, err
	}
	f := Freeze{
		Schema: freezeSchema, CodeRevision: revision, Files: files, Configuration: policy,
		CorpusSHA256: Digest(inputs[0].raw[0]), Splits: map[string]FrozenSplit{},
		Created: time.Now().UTC().Format(time.RFC3339),
	}
	for _, in := range inputs {
		if Digest(in.raw[0]) != f.CorpusSHA256 {
			return nil, errors.New("one freeze describes one corpus")
		}
		f.Splits[in.Split.Split] = FrozenSplit{SplitSHA256: Digest(in.raw[1]), RequiredSHA256: Digest(in.raw[2])}
	}
	return json.MarshalIndent(f, "", "  ")
}

func frozenFiles() (map[string]string, error) {
	root, err := repositoryRoot()
	if err != nil {
		return nil, err
	}
	files := map[string]string{}
	for _, dir := range frozenDirs {
		paths, err := filepath.Glob(filepath.Join(root, dir, "*.go"))
		if err != nil {
			return nil, err
		}
		if len(paths) == 0 {
			return nil, errors.New("frozen directory has no code: " + dir)
		}
		for _, path := range paths {
			if strings.HasSuffix(path, "_test.go") {
				continue
			}
			content, err := os.ReadFile(path)
			if err != nil {
				return nil, err
			}
			relative, err := filepath.Rel(root, path)
			if err != nil {
				return nil, err
			}
			files[filepath.ToSlash(relative)] = Digest(content)
		}
	}
	return files, nil
}

// VerifyFreeze rejects any changed code, policy, corpus, split or annotation.
func VerifyFreeze(data []byte, in Inputs) error {
	var f Freeze
	if err := strict(data, &f); err != nil {
		return err
	}
	if f.Schema != freezeSchema || f.CodeRevision == "" || len(f.Files) == 0 || len(f.CorpusSHA256) != digestLength {
		return errors.New("incomplete freeze manifest")
	}
	if f.CorpusSHA256 != Digest(in.raw[0]) {
		return errors.New("corpus differs from frozen digest")
	}
	split, ok := f.Splits[in.Split.Split]
	if !ok || split.SplitSHA256 != Digest(in.raw[1]) {
		return errors.New("split differs from frozen digest: " + in.Split.Split)
	}
	if split.RequiredSHA256 != Digest(in.raw[2]) {
		return errors.New("required parts differ from frozen digest: " + in.Split.Split)
	}
	if err := verifyPolicy(f.Configuration); err != nil {
		return err
	}
	return verifyFiles(f.Files)
}

func verifyPolicy(frozen json.RawMessage) error {
	expected, err := json.Marshal(Policy())
	if err != nil {
		return err
	}
	var declared, policy any
	if json.Unmarshal(frozen, &declared) != nil || json.Unmarshal(expected, &policy) != nil {
		return errors.New("invalid frozen policy")
	}
	a, errA := json.Marshal(declared)
	b, errB := json.Marshal(policy)
	if errA != nil || errB != nil || !bytes.Equal(a, b) {
		return errors.New("current policy differs from frozen policy")
	}
	return nil
}

func verifyFiles(frozen map[string]string) error {
	current, err := frozenFiles()
	if err != nil {
		return err
	}
	for path, digest := range current {
		if frozen[path] == "" {
			return errors.New("consumer file missing from freeze: " + path)
		}
		if frozen[path] != digest {
			return errors.New("frozen file changed: " + path)
		}
	}
	for path := range frozen {
		if current[path] == "" {
			return errors.New("frozen file removed or outside the inventory: " + strings.ToValidUTF8(path, "?"))
		}
	}
	return nil
}

func repositoryRoot() (string, error) {
	root, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		if _, err = os.Stat(filepath.Join(root, "go.work")); err == nil {
			return root, nil
		}
		parent := filepath.Dir(root)
		if parent == root {
			return "", errors.New("checkout root not found")
		}
		root = parent
	}
}
