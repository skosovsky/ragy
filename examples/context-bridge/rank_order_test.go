package bridge

import (
	"cmp"
	"fmt"
	"slices"
	"strconv"
	"testing"
)

type rankedID struct {
	id   string
	rank int
}

// TestRankOrderMatchesProducers compares rankOrderPossible with every order that
// the current ScoreRanker path and the v0.11.1 integer sort can produce.
func TestRankOrderMatchesProducers(t *testing.T) {
	for size := 1; size <= 4; size++ {
		t.Run(strconv.Itoa(size), func(t *testing.T) {
			// Arrange: ranks cover positions, the first rank past the batch and one float64 collision.
			ranks := []int{0, 1 << 53, 1<<53 + 1}
			for rank := 1; rank <= size+1; rank++ {
				ranks = append(ranks, rank)
			}
			sequences := rankSequences(size, ranks)
			produced := producibleOrders(sequences)
			for _, sequence := range sequences {
				inputs := make([]Input[struct{}], len(sequence))
				for i, item := range sequence {
					inputs[i].Rank, inputs[i].Reference.RecordID = item.rank, item.id
				}
				// Act
				accepted := rankOrderPossible(inputs)
				// Assert: no producible order is rejected and no other order is accepted.
				if want := produced[fmt.Sprint(sequence)]; accepted != want {
					t.Fatalf("%v accepted=%t, producible=%t", sequence, accepted, want)
				}
			}
		})
	}
}

func producibleOrders(batches [][]rankedID) map[string]bool {
	produced := map[string]bool{}
	for _, batch := range batches {
		for _, order := range producedOrders(batch) {
			produced[fmt.Sprint(order)] = true
		}
	}
	return produced
}

// producedOrders sorts one batch as the current adapter with memy.ScoreRanker and as v0.11.1.
func producedOrders(batch []rankedID) [][]rankedID {
	type item struct {
		rankedID

		ordinal int
	}
	items := make([]item, len(batch))
	for i, value := range batch {
		items[i] = item{value, value.rank}
		if value.rank == 0 {
			items[i].ordinal = i + 1
		}
	}
	orders := make([][]rankedID, 0, 2)
	for _, compare := range []func(a, b item) int{
		func(a, b item) int { return cmp.Compare(1/float64(b.ordinal), 1/float64(a.ordinal)) },
		func(a, b item) int { return cmp.Compare(a.ordinal, b.ordinal) },
	} {
		sorted := slices.Clone(items)
		slices.SortFunc(sorted, func(a, b item) int { return cmp.Or(compare(a, b), cmp.Compare(a.id, b.id)) })
		order := make([]rankedID, len(sorted))
		for i := range sorted {
			order[i] = sorted[i].rankedID
		}
		orders = append(orders, order)
	}
	return orders
}

// rankSequences enumerates every order of distinct IDs with every rank choice.
func rankSequences(size int, ranks []int) [][]rankedID {
	sequences := [][]rankedID{nil}
	for range size {
		var next [][]rankedID
		for _, prefix := range sequences {
			for i := range size {
				id := string(rune('a' + i))
				if slices.ContainsFunc(prefix, func(item rankedID) bool { return item.id == id }) {
					continue
				}
				for _, rank := range ranks {
					next = append(next, append(slices.Clone(prefix), rankedID{id, rank}))
				}
			}
		}
		sequences = next
	}
	return sequences
}
