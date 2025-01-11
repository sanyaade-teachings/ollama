package sample

import (
	"errors"
	"math"
	"sort"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/stat/sampleuv"
)

type Sampler interface {
	Sample([]float64) ([]float64, error)
}

type Temperature float64

func (s Temperature) Sample(t []float64) ([]float64, error) {
	// floats.Div(t, slices.Repeat([]float64{float64(s)}, len(t)))
	if s == 0 {
		return []float64{float64(floats.MaxIdx(t))}, nil
	}
	floats.Scale(1.0/float64(s), t)
	return t, nil
}

type softmax struct{}

func Softmax() Sampler {
	return softmax{}
}

func (softmax) Sample(t []float64) ([]float64, error) {
	return computeSoftmax(t)
}

// TODO: result could be cached
func computeSoftmax(t []float64) ([]float64, error) {
	floatSum := floats.Sum(t)
	floats.Scale(1.0/floatSum, t)
	for i := range t {
		t[i] = math.Exp(t[i])
	}
	return t, nil
}

type TopK int

func (k TopK) Sample(t []float64) ([]float64, error) {
	if k <= 0 {
		return nil, errors.New("k must be positive")
	}
	if int(k) >= len(t) {
		return t, nil
	}

	// Create indices slice
	indices := make([]int, len(t))
	for i := range indices {
		indices[i] = i
	}

	// Sort indices by values in descending order
	sort.Slice(indices, func(i, j int) bool {
		return t[indices[i]] > t[indices[j]]
	})

	// Set all values after top k to -inf
	for _, idx := range indices[k:] {
		t[idx] = math.Inf(-1)
	}

	return t, nil
}

type TopP float32

func (p TopP) Sample(t []float64) ([]float64, error) {
	if p <= 0 || p >= 1 {
		return t, nil
	}

	// Convert to probabilities using softmax
	probs, err := computeSoftmax(t)
	if err != nil {
		return nil, err
	}

	// Sort by probability (descending)
	indices := make([]int, len(probs))
	for i := range indices {
		indices[i] = i
	}
	sort.Slice(indices, func(i, j int) bool {
		return probs[indices[i]] > probs[indices[j]]
	})

	// Keep tokens until cumsum exceeds p
	cumsum := 0.0
	for i, idx := range indices {
		cumsum += probs[idx]
		if cumsum > float64(p) {
			// Zero out all remaining logits
			for _, idx := range indices[i+1:] {
				t[idx] = -math.Inf(-1)
			}
			break
		}
	}

	return t, nil
}

type MinP float32

func (p MinP) Sample(t []float64) ([]float64, error) {
	probs, err := computeSoftmax(t)
	if err != nil {
		return nil, err
	}

	maxProb := floats.Max(probs)
	pThreshold := float64(p) * maxProb

	for i := range probs {
		if probs[i] < pThreshold {
			t[i] = -math.Inf(-1)
		}
	}

	return t, nil
}

type weighed struct{}

func Weighed() Sampler {
	return weighed{}
}

func (s weighed) Sample(t []float64) ([]float64, error) {
	w := sampleuv.NewWeighted(t, nil)
	if v, ok := w.Take(); ok {
		return []float64{float64(v)}, nil
	}
	return nil, errors.New("no valid token found")
}

func Sample(floats []float64, samplers ...Sampler) ([]float64, error) {
	var err error
	for _, sampler := range samplers {
		floats, err = sampler.Sample(floats)
		if err != nil {
			return nil, err
		}
	}

	return floats, nil
}
