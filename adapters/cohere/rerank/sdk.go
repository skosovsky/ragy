package rerank

import (
	"io"
	"net/http"
	"slices"

	cohereclient "github.com/cohere-ai/cohere-go/v2/client"
	"github.com/cohere-ai/cohere-go/v2/core"
	"github.com/cohere-ai/cohere-go/v2/option"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/internal/nilvalue"
)

// SDK holds an official client configured for one immediate attempt.
type SDK struct{ client *cohereclient.Client }

// NewSDK borrows the host HTTP client. The transport and attempt count are
// fixed here and take precedence over any corresponding SDK options.
func NewSDK(transport core.HTTPClient, opts ...option.RequestOption) (*SDK, error) {
	if nilvalue.IsNil(transport) {
		return nil, ragy.ErrInvalidArgument
	}
	for _, opt := range opts {
		if h, ok := opt.(*core.HTTPHeaderOption); ok && (h == nil || h.HTTPHeader == nil) {
			return nil, ragy.ErrInvalidArgument
		}
		if nilvalue.IsNil(opt) {
			return nil, ragy.ErrInvalidArgument
		}
	}
	options := append(slices.Clone(opts), option.WithHTTPClient(singleAttempt{transport}), option.WithMaxAttempts(1))
	return &SDK{client: cohereclient.NewClient(options...)}, nil
}

// Mark failures before SDK decoding, even for host clients that do not
// wrap their errors in url.Error.
type transportError struct{ cause error }

func (*transportError) Error() string   { return "Cohere transport failed" }
func (f *transportError) Unwrap() error { return f.cause }

type singleAttempt struct{ next core.HTTPClient }

func (s singleAttempt) Do(req *http.Request) (*http.Response, error) {
	response, err := s.next.Do(req)
	if err != nil {
		return nil, &transportError{cause: err}
	}
	if response == nil || response.Body == nil {
		return nil, ragy.ErrProtocol
	}
	// The v2.20.1 retrier sleeps before checking its attempt limit. Convert only
	// statuses that trigger that sleep, leaving all other decoding to the SDK.
	code := response.StatusCode
	if code == http.StatusRequestTimeout || code == http.StatusTooManyRequests ||
		code >= http.StatusInternalServerError {
		return nil, core.NewAPIError(code, response.Header.Clone(), response.Body.Close())
	}
	if code >= http.StatusBadRequest {
		response.Body = errorBody{response.Body}
	}
	return response, nil
}

// errorBody ends early instead of failing. Otherwise the SDK loses the known status of an answer
// whose body is cut off (SDK-L12).
type errorBody struct{ io.ReadCloser }

func (b errorBody) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if err != nil {
		err = io.EOF
	}
	return n, err
}
