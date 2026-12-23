//go:build darwin || linux

package firstimport

import (
	"compress/gzip"
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

// site is a local server. The forbidden server counts requests that must not reach it.
type site struct {
	server    *httptest.Server
	forbidden atomic.Int32
}

func newSite(t *testing.T, routes map[string]http.HandlerFunc) *site {
	t.Helper()
	s := &site{}
	secret := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		s.forbidden.Add(1)
		_, _ = w.Write([]byte("internal secret"))
	}))
	t.Cleanup(secret.Close)
	mux := http.NewServeMux()
	mux.Handle("/away.md", http.RedirectHandler(secret.URL+"/internal.md", http.StatusFound))
	for path, route := range routes {
		mux.HandleFunc(path, route)
	}
	s.server = httptest.NewServer(mux)
	t.Cleanup(s.server.Close)
	return s
}

func (s *site) feed(pages ...string) *webFeed {
	home := s.server.URL
	config := localPages(nil)
	for _, page := range pages {
		config.Pages = append(config.Pages, home+page)
	}
	config.Allow = onlyHost(home)
	return newWebFeed(config)
}

// localPages allows the host of the first page.
func localPages(pages []string) webConfig {
	config := webConfig{
		Name: "site", Client: &http.Client{}, Pages: pages,
		MaxPages: 5, MaxRedirects: 1, MaxBytes: 64, Timeout: 5 * time.Second,
	}
	if len(pages) > 0 {
		config.Allow = onlyHost(pages[0])
	}
	return config
}

func onlyHost(allowed string) func(*url.URL) error {
	home, _ := url.Parse(allowed)
	return func(address *url.URL) error {
		if address.Scheme != home.Scheme || address.Host != home.Host || strings.HasPrefix(address.Path, "/private") {
			return errors.New("policy")
		}
		return nil
	}
}

func text(value string) http.HandlerFunc {
	return func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write([]byte(value)) }
}

func TestWebRefusesAddressesRedirectsAndSizes(t *testing.T) {
	// Arrange.
	s := newSite(t, map[string]http.HandlerFunc{
		"/guide.md": text(
			"guide",
		),
		"/exact.md":   text(strings.Repeat("a", 64)),
		"/large.md":   text(strings.Repeat("a", 65)),
		"/one.md":     http.RedirectHandler("/guide.md", http.StatusFound).ServeHTTP,
		"/two.md":     http.RedirectHandler("/one.md", http.StatusFound).ServeHTTP,
		"/hide.md":    http.RedirectHandler("/private/a.md", http.StatusFound).ServeHTTP,
		"/private/":   text("private"),
		"/gone.md":    http.NotFound,
		"/failing.md": func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(http.StatusBadGateway) },
		"/packed.md": func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Encoding", "gzip")
			packed := gzip.NewWriter(w)
			_, _ = packed.Write(make([]byte, 1<<20))
			_ = packed.Close()
		},
	})
	home := s.server.URL
	for name, test := range map[string]struct {
		key  string
		want error
	}{
		"other host":            {"http://127.0.0.1:1/guide.md", errForbidden},
		"other scheme":          {"file:///etc/passwd", errForbidden},
		"user in address":       {strings.Replace(home, "http://", "http://user:pass@", 1) + "/guide.md", errForbidden},
		"fragment":              {home + "/guide.md#part", errForbidden},
		"broken address":        {"http://[::1", errForbidden},
		"private path":          {home + "/private/a.md", errForbidden},
		"redirect to host":      {home + "/away.md", errForbidden},
		"redirect to path":      {home + "/hide.md", errForbidden},
		"two redirects":         {home + "/two.md", errLimit},
		"one redirect":          {home + "/one.md", nil},
		"large response":        {home + "/large.md", errLimit},
		"large packed response": {home + "/packed.md", errLimit},
		"exact size":            {home + "/exact.md", nil},
		"not found":             {home + "/gone.md", errMissing},
		"server error":          {home + "/failing.md", errMissing},
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			data, err := s.feed().Read(t.Context(), test.key)
			// Assert.
			if !errors.Is(err, test.want) || (err != nil) != (test.want != nil) || (data != nil) != (test.want == nil) {
				t.Fatal(string(data), err)
			}
		})
	}
	if s.forbidden.Load() != 0 {
		t.Fatal("a request reached the forbidden host")
	}
}

func TestWebKeepsTheApplicationRedirectPolicy(t *testing.T) {
	// Arrange.
	s := newSite(t, map[string]http.HandlerFunc{
		"/guide.md": text("guide"), "/one.md": http.RedirectHandler("/guide.md", http.StatusFound).ServeHTTP,
		"/hide.md": http.RedirectHandler("/private/a.md", http.StatusFound).ServeHTTP,
	})
	config, calls := localPages(nil), 0
	config.Allow = onlyHost(s.server.URL)
	config.Client.CheckRedirect = func(*http.Request, []*http.Request) error { calls++; return errors.New("application") }
	// Act.
	data, err := newWebFeed(config).Read(t.Context(), s.server.URL+"/one.md")
	// Assert.
	if err == nil || data != nil || calls != 1 {
		t.Fatal(string(data), err, calls)
	}
	// The client belongs to the application: its other requests follow only its own rule.
	response, err := config.Client.Get(s.server.URL + "/hide.md")
	if response != nil {
		_ = response.Body.Close()
	}
	if err == nil || errors.Is(err, errForbidden) || calls != 2 {
		t.Fatal(err, calls)
	}
}

func TestWebTellsItsDeadlineFromCancel(t *testing.T) {
	// Arrange. The body stalls after the headers.
	s := newSite(t, map[string]http.HandlerFunc{"/slow.md": func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("start"))
		_ = http.NewResponseController(w).Flush()
		<-r.Context().Done()
	}})
	slow := s.feed()
	slow.config.Timeout = 50 * time.Millisecond
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	// Act.
	data, err := slow.Read(t.Context(), s.server.URL+"/slow.md")
	canceled, cancelErr := s.feed().Read(ctx, s.server.URL+"/slow.md")
	// Assert.
	if !errors.Is(err, errTimeout) || data != nil {
		t.Fatal(string(data), err)
	}
	if !errors.Is(cancelErr, context.DeadlineExceeded) || errors.Is(cancelErr, errTimeout) || canceled != nil {
		t.Fatal(string(canceled), cancelErr)
	}
}

func TestWebListIsLimited(t *testing.T) {
	// Arrange.
	s := newSite(t, nil)
	// Act.
	five, err := s.feed("/1", "/2", "/3", "/4", "/5").List(t.Context())
	six, limitErr := s.feed("/1", "/2", "/3", "/4", "/5", "/6").List(t.Context())
	// Assert.
	if err != nil || len(five) != 5 || !errors.Is(limitErr, errLimit) || six != nil {
		t.Fatal(five, err, six, limitErr)
	}
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err = s.feed("/1").List(canceled); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
