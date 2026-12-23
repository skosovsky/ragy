//go:build darwin || linux

package spaceswitch

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"

	ragy "github.com/skosovsky/ragy"
)

// change is one journal line. Sum covers every line up to this one.
type change struct {
	Position int64    `json:"position"`
	Document document `json:"document"`
	Sum      string   `json:"sum"`
}

// journal is the only record of the source. Every pair follows it on its own.
type journal struct {
	mu         sync.RWMutex
	file       *os.File
	size       int64
	changes    []change
	restricted int64
	broken     error
}

func openJournal(name string) (*journal, error) {
	file, err := os.OpenFile(name, os.O_CREATE|os.O_RDWR, privateFile)
	if err != nil {
		return nil, err
	}
	j := &journal{file: file}
	if err = j.load(); err != nil {
		return nil, errors.Join(err, file.Close())
	}
	return j, nil
}

func (j *journal) load() error {
	data, err := io.ReadAll(j.file)
	if err != nil {
		return err
	}
	// Only a line without its end was never confirmed. Every full line must be right.
	whole := data[:bytes.LastIndexByte(data, '\n')+1]
	for line := range bytes.Lines(whole) {
		var c change
		if json.Unmarshal(line, &c) != nil {
			return ragy.ErrProtocol
		}
		expected, nextErr := j.next(c.Document)
		if nextErr != nil || c != expected {
			return ragy.ErrProtocol
		}
		j.admit(c)
	}
	j.size = int64(len(whole))
	if len(whole) < len(data) {
		return errors.Join(j.file.Truncate(j.size), j.file.Sync())
	}
	return nil
}

func (j *journal) next(d document) (change, error) {
	if err := d.validate(); err != nil {
		return change{}, err
	}
	encoded, err := json.Marshal(d)
	if err != nil {
		return change{}, err
	}
	last := j.last()
	return change{Position: last.Position + 1, Document: d, Sum: digest(last.Sum, string(encoded))}, nil
}

func (d document) validate() error {
	valid := d.Key != "" && utf8.ValidString(d.Key) && utf8.ValidString(d.Text) && utf8.ValidString(d.Group) &&
		len(d.Key)+len(d.Group) <= maxNameBytes && len(d.Text) <= maxDocumentBytes
	if d.Deleted {
		valid = valid && d.Text == "" && d.Group == ""
	} else {
		valid = valid && strings.TrimSpace(d.Group) != "" && len(paragraphs(d.Text)) > 0 &&
			len(paragraphs(d.Text)) <= maxParagraphs
	}
	if !valid {
		return ragy.ErrInvalidArgument
	}
	return nil
}

func (j *journal) last() mark {
	if len(j.changes) == 0 {
		return mark{}
	}
	c := j.changes[len(j.changes)-1]
	return mark{Position: c.Position, Sum: c.Sum}
}

func (j *journal) admit(c change) {
	// A removal and a new group take something away from a reader. New text does not.
	for _, earlier := range slices.Backward(j.changes) {
		if earlier.Document.Key != c.Document.Key {
			continue
		}
		if !earlier.Document.Deleted && earlier.Document.Group != c.Document.Group {
			j.restricted = c.Position
		}
		break
	}
	j.changes = append(j.changes, c)
}

// append refuses a change after which the live paragraphs would not fit into an index.
func (j *journal) append(d document, entries int) error {
	j.mu.Lock()
	defer j.mu.Unlock()
	if j.broken != nil {
		return j.broken
	}
	c, err := j.next(d)
	if err != nil {
		return err
	}
	if j.live(d) > entries {
		return errFull
	}
	line, err := json.Marshal(c)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	if _, err = j.file.WriteAt(line, j.size); err == nil {
		err = j.file.Sync()
	}
	if err != nil {
		// The line may be on the disk. Without a sure removal only a reopened journal knows.
		if undo := errors.Join(j.file.Truncate(j.size), j.file.Sync()); undo != nil {
			j.broken = errors.Join(err, undo)
		}
		return err
	}
	j.size += int64(len(line))
	j.admit(c)
	return nil
}

// live counts the paragraphs that every pair has to hold after one more change.
func (j *journal) live(next document) int {
	parts := map[string]int{}
	for _, c := range j.changes {
		parts[c.Document.Key] = len(paragraphs(c.Document.Text))
	}
	parts[next.Key] = len(paragraphs(next.Text))
	total := 0
	for _, count := range parts {
		total += count
	}
	return total
}

func (j *journal) head() mark {
	j.mu.RLock()
	defer j.mu.RUnlock()
	return j.last()
}

// restriction is the position of the last removal or lost right.
func (j *journal) restriction() int64 {
	j.mu.RLock()
	defer j.mu.RUnlock()
	return j.restricted
}

func (j *journal) contains(m mark) bool {
	if m == (mark{}) {
		return true
	}
	j.mu.RLock()
	defer j.mu.RUnlock()
	return m.Position > 0 && m.Position <= int64(len(j.changes)) && j.changes[m.Position-1].Sum == m.Sum
}

// between returns the last change of every key after one position and up to another.
func (j *journal) between(after, upTo int64) []change {
	j.mu.RLock()
	defer j.mu.RUnlock()
	seen := map[string]bool{}
	var out []change
	for _, c := range slices.Backward(j.changes[after:upTo]) {
		if !seen[c.Document.Key] {
			seen[c.Document.Key] = true
			out = append(out, c)
		}
	}
	slices.Reverse(out)
	return out
}

// of returns every change of one document.
func (j *journal) of(key string) []change { return j.later(change{Document: document{Key: key}}) }

// later returns every following change of the same document.
func (j *journal) later(c change) []change {
	j.mu.RLock()
	defer j.mu.RUnlock()
	var out []change
	for _, next := range j.changes[c.Position:] {
		if next.Document.Key == c.Document.Key {
			out = append(out, next)
		}
	}
	return out
}

// retained returns the exact text of a revision. The latest text never replaces it.
func (j *journal) retained(key, revision, group string) (string, bool) {
	j.mu.RLock()
	defer j.mu.RUnlock()
	for _, c := range j.changes {
		if c.Document.Key == key && c.Document.Group == group && digest(c.Document.Text) == revision {
			return c.Document.Text, true
		}
	}
	return "", false
}

func (j *journal) Close() error { return j.file.Close() }

// digest separates its parts, so two different lists never give one value.
func digest(parts ...string) string {
	encoded, _ := json.Marshal(parts)
	sum := sha256.Sum256(encoded)
	return hex.EncodeToString(sum[:])
}

// readJSON accepts exactly one value with known fields.
func readJSON(name string, value any) error {
	data, err := os.ReadFile(name)
	if err != nil {
		return err
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if decoder.Decode(value) != nil {
		return ragy.ErrProtocol
	}
	if _, err = decoder.Token(); !errors.Is(err, io.EOF) {
		return ragy.ErrProtocol
	}
	return nil
}

// writeJSON replaces the file as a whole: after a crash it is either old or new.
func writeJSON(name string, value any) error {
	data, err := json.Marshal(value)
	if err != nil {
		return err
	}
	directory := filepath.Dir(name)
	temporary, err := os.CreateTemp(directory, temporaryPrefix+"*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(temporary.Name()) }()
	_, err = temporary.Write(data)
	if err = errors.Join(err, temporary.Sync(), temporary.Close()); err != nil {
		return err
	}
	if err = os.Rename(temporary.Name(), name); err != nil {
		return err
	}
	return syncFolder(directory)
}

func syncFolder(name string) error {
	folder, err := os.Open(name)
	if err != nil {
		return err
	}
	return errors.Join(folder.Sync(), folder.Close())
}

func exists(name string) (bool, error) {
	_, err := os.Lstat(name)
	if errors.Is(err, fs.ErrNotExist) {
		return false, nil
	}
	return err == nil, err
}
