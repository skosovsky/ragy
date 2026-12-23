//go:build darwin || linux

package firstimport

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"time"
)

// webConfig comes from the application. Client carries its network rights and secrets,
// Allow is its address policy. Pages must hold no tokens: a key is stored in the ledger.
type webConfig struct {
	Name         string
	Client       *http.Client
	Allow        func(*url.URL) error
	Pages        []string
	MaxPages     int
	MaxRedirects int
	MaxBytes     int64
	Timeout      time.Duration
}

type webFeed struct {
	config webConfig
	client *http.Client
}

func newWebFeed(config webConfig) *webFeed {
	client := *config.Client
	application := client.CheckRedirect
	client.CheckRedirect = func(next *http.Request, via []*http.Request) error {
		if len(via) > config.MaxRedirects {
			return fmt.Errorf("%w: redirects", errLimit)
		}
		if err := allowed(config, next.URL); err != nil {
			return err
		}
		if application != nil {
			return application(next, via)
		}
		return nil
	}
	return &webFeed{config: config, client: &client}
}

func (f *webFeed) Name() string { return f.config.Name }

func (f *webFeed) List(ctx context.Context) ([]string, error) {
	if len(f.config.Pages) > f.config.MaxPages {
		return nil, fmt.Errorf("%w: pages", errLimit)
	}
	return slices.Clone(f.config.Pages), ctx.Err()
}

func (f *webFeed) Read(ctx context.Context, key string) ([]byte, error) {
	address, err := url.Parse(key)
	if err != nil {
		return nil, fmt.Errorf("%w: address", errForbidden)
	}
	if err = allowed(f.config, address); err != nil {
		return nil, err
	}
	bounded, cancel := context.WithTimeout(ctx, f.config.Timeout)
	defer cancel()
	data, err := f.fetch(bounded, key)
	if err != nil && ctx.Err() == nil && errors.Is(bounded.Err(), context.DeadlineExceeded) {
		return nil, errors.Join(errTimeout, err)
	}
	return data, err
}

func (f *webFeed) fetch(ctx context.Context, key string) ([]byte, error) {
	request, err := http.NewRequestWithContext(ctx, http.MethodGet, key, http.NoBody)
	if err != nil {
		return nil, fmt.Errorf("%w: address", errForbidden)
	}
	response, err := f.client.Do(request)
	if err != nil {
		if errors.Is(err, errForbidden) || errors.Is(err, errLimit) {
			return nil, err
		}
		return nil, errors.Join(errMissing, err)
	}
	defer func() { _ = response.Body.Close() }()
	if response.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%w: status %d", errMissing, response.StatusCode)
	}
	return readLimited(response.Body, f.config.MaxBytes)
}

func allowed(config webConfig, address *url.URL) error {
	if address.Host == "" || address.User != nil || address.Fragment != "" {
		return fmt.Errorf("%w: address", errForbidden)
	}
	if err := config.Allow(address); err != nil {
		return errors.Join(errForbidden, err)
	}
	return nil
}
