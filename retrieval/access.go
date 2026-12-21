package retrieval

import (
	"context"
	"errors"
	"reflect"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/filter"
	"github.com/skosovsky/ragy/internal/nilvalue"
)

// UnrestrictedRead explicitly chooses the unrestricted live-read profile.
// It does not claim managed publication/snapshot consistency.
func UnrestrictedRead() access.Binding { return access.Unrestricted() }

// ReadCapabilityProvider declares target schema and enforcement guarantees.
// A declaration is a contract, backed by adapter conformance, not a Go sandbox.
type ReadCapabilityProvider interface {
	Schema() filter.Schema
	ReadCapabilities() access.Capabilities
}

// PublicationAdmission explicitly admits a partial pin before target I/O. A host
// implementation must reject excluded targets and preserve incomplete coverage.
type PublicationAdmission interface {
	AdmitPublication(access.Publication) error
}

// PrepareRead checks target admission and mandatory intersection before target I/O.
func PrepareRead[TIntent, TRequestMeta any](
	ctx context.Context,
	req Request[TIntent, TRequestMeta],
	provider ReadCapabilityProvider,
) (Request[TIntent, TRequestMeta], error) {
	if isNilReadTarget(provider) {
		return req, access.Protect(ragy.ErrInvalidArgument)
	}
	if err := req.Read.Check(ctx); err != nil {
		return req, err
	}
	if req.Read.Publication().IsPartial() {
		admission, ok := provider.(PublicationAdmission)
		if !ok {
			return req, access.UnsupportedCapability(ragy.ErrUnsupported)
		}
		if err := admission.AdmitPublication(req.Read.Publication()); err != nil {
			return req, err
		}
	}
	query := req.Options.Filters
	if req.Plan != nil {
		combined, err := filter.Intersect(provider.Schema(), query, req.Plan.Filters)
		if err != nil {
			return req, access.UnsupportedCapability(err)
		}
		query = combined
	}
	effective, err := req.Read.Prepare(ctx, provider.Schema(), query, provider.ReadCapabilities())
	if err != nil {
		return req, err
	}
	req.Options.Filters = effective
	return req, nil
}

func admitBackendRead[TIntent, TRequestMeta any](
	ctx context.Context,
	req Request[TIntent, TRequestMeta],
	backend any,
) error {
	_, err := inspectBackendRead(ctx, req, backend)
	return err
}

func inspectBackendRead[TIntent, TRequestMeta any](
	ctx context.Context,
	req Request[TIntent, TRequestMeta],
	backend any,
) (ReadCoverage, error) {
	if err := req.Read.Check(ctx); err != nil {
		return UnobservedReadCoverage(), err
	}
	if isNilReadTarget(backend) {
		return UnobservedReadCoverage(), access.Protect(ragy.ErrInvalidArgument)
	}
	if req.Read.IsScoped() || !req.Read.Publication().IsCurrent() {
		provider, ok := backend.(ReadCapabilityProvider)
		if !ok {
			return UnobservedReadCoverage(), access.UnsupportedCapability(ragy.ErrUnsupported)
		}
		if _, err := PrepareRead(ctx, req, provider); err != nil {
			return UnobservedReadCoverage(), err
		}
		if admission, ok := backend.(RequestReadAdmission[TIntent, TRequestMeta]); ok {
			return InspectRead(ctx, req, admission)
		}
		return BindPublicationCoverage(req.Read, CompleteReadCoverage()), nil
	}
	return ReadCoverage{state: CoverageUnrestricted, skipped: nil}, nil
}

func isNilReadTarget(target any) bool {
	if target == nil {
		return true
	}
	value := reflect.ValueOf(target)
	switch value.Kind() {
	case reflect.Pointer, reflect.Interface, reflect.Func, reflect.Map, reflect.Slice, reflect.Chan:
		return value.IsNil()
	case reflect.Invalid,
		reflect.Bool,
		reflect.Int,
		reflect.Int8,
		reflect.Int16,
		reflect.Int32,
		reflect.Int64,
		reflect.Uint,
		reflect.Uint8,
		reflect.Uint16,
		reflect.Uint32,
		reflect.Uint64,
		reflect.Uintptr,
		reflect.Float32,
		reflect.Float64,
		reflect.Complex64,
		reflect.Complex128,
		reflect.Array,
		reflect.String,
		reflect.Struct,
		reflect.UnsafePointer:
		return false
	default:
		return false
	}
}

// DeliverRead suppresses every result when protection/freshness fails, including
// partial target returns. It must be called before exposing a payload downstream.
func DeliverRead[TMeta any](
	ctx context.Context,
	binding access.Binding,
	rs ResultSet[TMeta],
	err error,
	resolver IdentityResolver[TMeta],
) (ResultSet[TMeta], error) {
	if readErr := readDeliveryError(ctx, binding, err); readErr != nil {
		empty := NewResultSet[TMeta](nil, resolver)
		return empty, suppressErrorPayload(readErr, empty)
	}
	if nilvalue.IsNil(rs) {
		rs = NewResultSet[TMeta](nil, resolver)
	}
	return rs, syncPartialFailureResult(err, rs)
}
func readDeliveryError(ctx context.Context, binding access.Binding, err error) error {
	if gateErr := binding.Check(ctx); gateErr != nil {
		return &access.ProtectionError{Cause: errors.Join(gateErr, err)}
	}
	if access.IsProtectionFailure(err) {
		return &access.ProtectionError{Cause: err}
	}
	return nil
}

func finishReadResult[TMeta, TExecMeta any](
	ctx context.Context,
	binding access.Binding,
	result RetrievalResult[TMeta, TExecMeta],
	err error,
	resolver IdentityResolver[TMeta],
) (RetrievalResult[TMeta, TExecMeta], error) {
	if readErr := readDeliveryError(ctx, binding, err); readErr != nil {
		return suppressExecutionRead(result, readErr, resolver)
	}
	result.Coverage = BindPublicationCoverage(binding, result.Coverage)
	return result, syncPartialFailureResult(err, result.ResultSet)
}

// DeliverExecutionRead checks the final publication gate while retaining recovered
// execution causes. A successful rescue remains successful. Callers must retain
// the original envelope until publication and use the returned envelope thereafter.
// On rejection all documents, execution metadata and diagnostic payload views are
// suppressed; recovered identities are transferred into the returned error.
// Caller-owned error types remain responsible for their own private payloads.
func DeliverExecutionRead[TMeta, TExecMeta any](
	ctx context.Context,
	binding access.Binding,
	result RetrievalResult[TMeta, TExecMeta],
	err error,
	resolver IdentityResolver[TMeta],
) (RetrievalResult[TMeta, TExecMeta], error) {
	resolver = executionResolver(resolver)
	if nilvalue.IsNil(result.ResultSet) {
		result.ResultSet = NewResultSet[TMeta](nil, resolver)
	}
	return finishReadResult(ctx, binding, result, err, resolver)
}

// suppressExecutionRead handles an already detected rejection without another gate.
func suppressExecutionRead[TMeta, TExecMeta any](
	result RetrievalResult[TMeta, TExecMeta],
	readErr error,
	resolver IdentityResolver[TMeta],
) (RetrievalResult[TMeta, TExecMeta], error) {
	terminal := &access.ProtectionError{Cause: combineRecoveredCauses(readErr, result.recoveredCause)}
	var zero TExecMeta
	empty := emptyRetrievalResult[TMeta](resolver, zero)
	return empty, suppressErrorPayload(terminal, empty.ResultSet)
}
