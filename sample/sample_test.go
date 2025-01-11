package sample

import (
	"slices"
	"testing"
)

func TestSoftmax(t *testing.T) {
	probs, err := computeSoftmax([]float64{-3, -2, -1, 0, 1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}

	slices.Sort(probs)
	t.Log(probs)
}
