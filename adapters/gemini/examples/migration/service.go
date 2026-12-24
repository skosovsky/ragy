//go:build darwin || linux

package main

import (
	"context"
	"encoding/json"
	"errors"
	"hash/fnv"
	"io"
	"math"
	"net"
	"net/http"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/genai"
)

// service answers like batchEmbedContents on the local machine. It has no model: a vector
// counts words, and the place of a word depends on the name of the model.
type service struct {
	mu       sync.Mutex
	requests []batch

	refused   string             // this model gets status 503
	stopAfter int                // every request after this number gets status 503, zero never
	width     int                // zero means the requested width
	silent    bool               // no usage in the answer
	arrived   func(model string) // called for every request, if set
}

// batch is the documented request.
type batch struct {
	model    string
	Requests []struct {
		Model     string `json:"model"`
		TaskType  string `json:"taskType"`
		Dimension int    `json:"outputDimensionality"`
		Content   struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"content"`
	} `json:"requests"`
}

func newService() *service { return &service{} }

func (s *service) set(change func(*service)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	change(s)
}

func (s *service) recorded() []batch {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.requests)
}

// start listens on a free local port.
func (s *service) start(ctx context.Context) (string, func(), error) {
	var config net.ListenConfig
	listener, err := config.Listen(ctx, "tcp", "127.0.0.1:0")
	if err != nil {
		return "", nil, err
	}
	server := &http.Server{Handler: s, ReadHeaderTimeout: time.Second}
	done := make(chan struct{})
	go func() {
		defer close(done)
		_ = server.Serve(listener)
	}()
	return "http://" + listener.Addr().String(), func() { _ = server.Close(); <-done }, nil
}

// localSDK is the official client with a local address and no key of yours.
func localSDK(ctx context.Context, address string) (*genai.Client, error) {
	return genai.NewClient(ctx, &genai.ClientConfig{
		APIKey: "local-fixture", Backend: genai.BackendGeminiAPI,
		HTTPClient: &http.Client{
			Transport:     &http.Transport{Proxy: nil},
			CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
		},
		HTTPOptions: genai.HTTPOptions{BaseURL: address, APIVersion: "v1beta"},
	})
}

func (s *service) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	request := batch{
		model: strings.TrimSuffix(strings.TrimPrefix(r.URL.Path, "/v1beta/models/"), ":batchEmbedContents"),
	}
	body, err := io.ReadAll(r.Body)
	if err != nil || json.Unmarshal(body, &request) != nil {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	arrived := s.arrived
	s.mu.Unlock()
	if arrived != nil {
		arrived(request.model)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.requests = append(s.requests, request)
	if s.refused == request.model || s.stopAfter > 0 && len(s.requests) > s.stopAfter {
		w.WriteHeader(http.StatusServiceUnavailable)
		return
	}
	type values struct {
		Values []float64 `json:"values"`
	}
	var answer struct {
		Embeddings []values       `json:"embeddings"`
		Usage      map[string]int `json:"usageMetadata,omitempty"`
	}
	tokens := 0
	for _, item := range request.Requests {
		text, err := plain(request.model, item.TaskType, item.Content.Parts[0].Text)
		if err != nil {
			w.WriteHeader(http.StatusBadRequest)
			return
		}
		width := item.Dimension
		if s.width != 0 {
			width = s.width
		}
		vector, words := count(request.model, text, width)
		tokens += words
		answer.Embeddings = append(answer.Embeddings, values{vector})
	}
	if !s.silent {
		answer.Usage = map[string]int{"promptTokenCount": tokens}
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(answer)
}

// plain checks how each model is told the purpose and returns the text without it.
func plain(model, task, text string) (string, error) {
	if model == oldModel {
		if !strings.HasPrefix(task, "RETRIEVAL_") || prepared(text) {
			return "", errors.New("the old model takes the purpose in taskType")
		}
		return text, nil
	}
	place := instruction.FindStringIndex(text)
	if task != "" || place == nil || prepared(text[place[1]:]) {
		return "", errors.New("the new model takes the purpose in one instruction")
	}
	return text[place[1]:], nil
}

func count(model, text string, width int) ([]float64, int) {
	vector := make([]float64, width)
	words := strings.Fields(strings.ToLower(text))
	for _, word := range words {
		sum := fnv.New32a()
		_, _ = io.WriteString(sum, model+strings.Trim(word, ".,?"))
		vector[int(sum.Sum32())%width]++
	}
	if model == newModel {
		// Google normalizes the short vectors of the new model only.
		var square float64
		for _, x := range vector {
			square += x * x
		}
		for i := range vector {
			vector[i] /= math.Sqrt(square)
		}
	}
	return vector, len(words)
}
