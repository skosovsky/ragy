//go:build darwin || linux

package main

import (
	"encoding/json"
	"hash/fnv"
	"net/http"
	"slices"
	"strings"
	"sync"
)

// service imitates the endpoint inside the process. A vector has the words of its chunk and,
// with less weight, the words of the neighbours. It shows the order of calls, not a quality.
type service struct {
	mu     sync.Mutex
	groups [][]string // documents only
	calls  int
	fail   bool
	onCall func() // a test changes the source during a call
}

func (s *service) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	type item struct {
		Index     int       `json:"index"`
		Embedding []float32 `json:"embedding"`
	}
	type group struct {
		Index int    `json:"index"`
		Data  []item `json:"data"`
	}
	var request struct {
		Inputs    [][]string `json:"inputs"`
		InputType string     `json:"input_type"`
	}
	if json.NewDecoder(r.Body).Decode(&request) != nil {
		http.Error(w, "", http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.calls++
	if s.onCall != nil {
		s.onCall()
	}
	if s.fail {
		http.Error(w, "", http.StatusServiceUnavailable)
		return
	}
	if request.InputType == "document" {
		s.groups = append(s.groups, request.Inputs...)
	}
	var data []group
	tokens := 0
	for g, texts := range request.Inputs {
		next := group{Index: g}
		for i, text := range texts {
			tokens += len(strings.Fields(text))
			vector := make([]float32, dimension)
			addWords(vector, 2, text)
			addWords(vector, 1, slices.Delete(slices.Clone(texts), i, i+1)...)
			// A service may give slightly other numbers for the same text.
			vector[0] += float32(s.calls) / 1000 //nolint:mnd // too little to change the order
			next.Data = append(next.Data, item{Index: i, Embedding: vector})
		}
		data = append(data, next)
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"data": data, "model": model, "usage": map[string]int{"total_tokens": tokens},
	})
}

func addWords(vector []float32, weight float32, texts ...string) {
	for _, text := range texts {
		for word := range strings.FieldsSeq(strings.ToLower(text)) {
			sum := fnv.New32a()
			_, _ = sum.Write([]byte(strings.Trim(word, ".,:?")))
			vector[sum.Sum32()%dimension] += weight
		}
	}
}

// take returns what the service has received since the last call.
func (s *service) take() ([][]string, int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	groups, calls := s.groups, s.calls
	s.groups, s.calls = nil, 0
	return groups, calls
}

func (s *service) setFail(fail bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.fail = fail
}
