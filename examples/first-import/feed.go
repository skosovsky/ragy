//go:build darwin || linux

package firstimport

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"unicode/utf8"

	"github.com/skosovsky/ragy/lifecycle"
)

var (
	errForbidden  = errors.New("first import: outside the allowed area")
	errLimit      = errors.New("first import: read limit exceeded")
	errTimeout    = errors.New("first import: document deadline exceeded")
	errMissing    = errors.New("first import: document cannot be read")
	errUnreadable = errors.New("first import: document has no usable text")
)

// feed reads one source. List returns every key within the limits or an error,
// never a shortened list. Read applies its own limits, so a saved key is safe to repeat.
type feed interface {
	Name() string
	List(ctx context.Context) ([]string, error)
	Read(ctx context.Context, key string) ([]byte, error)
}

// reason keeps a code only: an error text may hold an address or a path.
func reason(err error) string {
	for _, known := range []struct {
		err  error
		code string
	}{
		{errForbidden, "forbidden"}, {errLimit, "too_large"}, {errTimeout, "timeout"},
		{errMissing, "missing"}, {errUnreadable, "unreadable"},
		{lifecycle.ErrOutcomeUnknown, reasonUnknown}, {lifecycle.ErrConflict, "conflict"},
	} {
		if errors.Is(err, known.err) {
			return known.code
		}
	}
	return "failed"
}

// digest separates the parts by their JSON encoding, so two lists never meet in one value.
func digest(parts ...string) string {
	encoded, _ := json.Marshal(parts)
	return revisionOf(encoded)
}

// savable tells whether JSON returns the same text. It would replace invalid UTF-8.
func savable(text string) bool { return text != "" && utf8.ValidString(text) }

func revisionOf(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
