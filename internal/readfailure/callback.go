// Package readfailure retains callback classifications across protected delivery
// without exposing callback error text or payload-bearing error objects.
package readfailure

import (
	"context"
	"errors"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
)

// Join preserves gate protection and callback identity/classification through
// [errors.Is]. Only gate errors are unwrapped: [errors.As] cannot recover a private
// callback payload. Custom error Is/Unwrap remains cooperative host code.
func Join(gate, callback error) error {
	if gate == nil {
		return callback
	}
	if callback == nil {
		return gate
	}
	return &access.ProtectionError{Cause: &callbackError{gate: gate, callback: callback}}
}

// Gate returns the read failure that Join combined with a callback failure, or
// nil. A caller that replaces the callback classification passes it to Join
// again, so a denial observed only once is not lost.
func Gate(err error) error {
	if joined, ok := errors.AsType[*callbackError](err); ok {
		return joined.gate
	}
	return nil
}

// Check applies a final read gate without erasing an already observed callback
// cause. It sanitizes independently protected failures under the access contract.
func Check(ctx context.Context, read access.Binding, callback error) error {
	if gate := read.Check(ctx); gate != nil {
		return Join(gate, callback)
	}
	if access.IsProtectionFailure(callback) {
		return access.Protect(callback)
	}
	return callback
}

type callbackError struct {
	gate     error
	callback error
}

func (*callbackError) Error() string          { return "protected callback failure" }
func (e *callbackError) Unwrap() error        { return e.gate }
func (e *callbackError) Is(target error) bool { return errors.Is(e.callback, target) }

// Projection protects metadata carried by a failed scoped encoder. Only the
// public protocol classification and [errors.Is] matches cross the boundary.
func Projection(read access.Binding, err error) error {
	if err == nil || !read.IsScoped() {
		return err
	}
	return Join(access.NonSkippable(ragy.ErrProtocol), err)
}
