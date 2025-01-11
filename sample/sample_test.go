package sample

import (
	"testing"

	"gonum.org/v1/gonum/floats"
)

func TestSoftmax(t *testing.T) {
	probs, err := computeSoftmax([]float64{-3, -2, -1, 0, 1, 2, 4})
	if err != nil {
		t.Fatal(err)
	}

	realProbs := []float64{0.000751406628089903, 0.0020425349829204676, 0.005552185728064613, 0.015092405572827691, 0.04102541181635154, 0.11151863144543739, 0.8240174238263085}
	if !floats.Equal(probs, realProbs) {
		t.Fatalf("probs: %v, realProbs: %v", probs, realProbs)
	}
}
