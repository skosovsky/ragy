//go:build darwin || linux

// Package spaceswitch moves one local index to another embedding space and back.
// It is a host example: ragy has no migration coordinator.
package spaceswitch

import (
	"context"
	"errors"
	"strings"
	"time"

	"github.com/skosovsky/ragy/embedding"
)

const (
	corpus        = "handbook"
	indexTarget   = "dense"
	originalsName = "originals"
	textVersion   = "text/v1"

	maxLedgerBytes   = 8 << 20
	maxRecordBytes   = 1 << 20
	maxDocumentBytes = 32 << 10
	maxParagraphs    = 32
	stagePrefix      = ".stage-" // an unfinished copy of dense/persistent
	maxNameBytes     = 1 << 10

	privateFolder = 0o700
	privateFile   = 0o600
)

var (
	errBusy      = errors.New("space switch: another process holds the root")
	errBehind    = errors.New("space switch: the pair has not applied the journal")
	errIndex     = errors.New("space switch: the index differs from the journal")
	errCopy      = errors.New("space switch: the copy is not usable")
	errRetired   = errors.New("space switch: the pair is retired")
	errInUse     = errors.New("space switch: the pair is in use")
	errFull      = errors.New("space switch: the index has no room")
	errSelection = errors.New("space switch: the selection is lost or unknown")
)

// document is the full state of one source document. Group is the only right here.
type document struct {
	Key     string `json:"key"`
	Text    string `json:"text"`
	Group   string `json:"group"`
	Deleted bool   `json:"deleted"`
}

// mark names one journal position and the digest of everything up to it.
type mark struct {
	Position int64  `json:"position"`
	Sum      string `json:"sum"`
}

// selection is the single decision of the host: which index is read with which encoder.
type selection struct {
	Active   string   `json:"active"`
	Previous string   `json:"previous"` // the pair of a rollback, empty after one
	Since    mark     `json:"since"`
	Decision int64    `json:"decision"` // grows with every change of this file
	Retired  []string `json:"retired"`
}

// gate is a lock that can be awaited with a deadline.
type gate chan struct{}

func newGate() gate { return make(gate, 1) }

func (g gate) hold(ctx context.Context) error {
	select {
	case g <- struct{}{}:
		if err := ctx.Err(); err != nil {
			g.release() // select chooses at random when both are ready
			return err
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// try never waits.
func (g gate) try() bool {
	select {
	case g <- struct{}{}:
		return true
	default:
		return false
	}
}

func (g gate) release() { <-g }

// limits are set before the first measurement. A zero limit admits no use, and a zero MinRecall refuses.
type limits struct {
	MinRecall      float64
	MaxP95         time.Duration
	MaxCatchUp     time.Duration
	MaxSwitch      time.Duration
	MaxIndexGrowth float64
	MaxInputTokens int64
	// MaxUnknownCalls admits calls whose usage was lost. They are never counted as free.
	MaxUnknownCalls int
	// MaxIndexEntries bounds the live paragraphs of the source and the copies in an index.
	MaxIndexEntries int
}

// spending keeps observed calls, known units and unknown bills apart. A call is counted
// before it starts, so a crash leaves it unknown and never free.
type spending struct {
	Calls             int   `json:"calls"`
	Documents         int   `json:"documents"`
	Vectors           int   `json:"vectors"`
	InputTokens       int64 `json:"known_input_tokens"`
	UnknownTokenCalls int   `json:"calls_with_unknown_tokens"`
	BilledUnits       int64 `json:"known_billed_units"`
	UnknownBillCalls  int   `json:"calls_with_unknown_bill"`
}

func (s *spending) observe(usage embedding.Usage) {
	if usage.Validate() != nil {
		return
	}
	if usage.InputTokensKnown {
		s.InputTokens += usage.InputTokens
		s.UnknownTokenCalls--
	}
	if usage.BilledUnitsKnown {
		s.BilledUnits += usage.BilledUnits
		s.UnknownBillCalls--
	}
}

// question has one needed paragraph, named by a verbatim quote from it.
type question struct{ Text, Group, Key, Quote string }

// quality is measured with the same questions on both pairs.
type quality struct {
	Questions, Found, Delivered, Quoted, Denied int
	P95                                         time.Duration
}

func (q quality) recall() float64 {
	if q.Questions == 0 {
		return 0
	}
	return float64(q.Found) / float64(q.Questions)
}

// refusal lists every reason, so one attempt shows the whole distance to the switch.
type refusal struct{ Reasons []string }

func (r *refusal) Error() string { return "space switch refused: " + strings.Join(r.Reasons, ", ") }

// receipt proves that a copy was restored and read. It belongs to one journal.
type receipt struct {
	At    mark
	Files int
	Bytes int64
}

// approval allows a switch to exactly this pair. It is not a lease: Switch checks again.
type approval struct {
	target   string
	profile  string
	decision int64
	Old, New quality
}
