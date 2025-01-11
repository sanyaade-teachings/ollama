package sample

import (
	"errors"
	"fmt"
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
	for i := range t {
		t[i] = math.Exp(t[i])
	}

	floatSum := floats.Sum(t)
	if floatSum == 0 {
		return nil, errors.New("no valid tokens found")
	}
	floats.Scale(1.0/floatSum, t)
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

	indices := make([]int, len(t))
	for i := range indices {
		indices[i] = i
	}

	sort.Slice(indices, func(i, j int) bool {
		return t[indices[i]] > t[indices[j]]
	})

	for _, idx := range indices[k:] {
		t[idx] = math.NaN()
	}

	return t, nil
}

type TopP float32

func (p TopP) Sample(t []float64) ([]float64, error) {
	if p <= 0 || p >= 1 {
		return nil, errors.New("p must be between 0 and 1")
	}
	fmt.Printf("p: %v\n", p)

	probs, err := computeSoftmax(t)
	if err != nil {
		return nil, err
	}

	indices := make([]int, len(probs))
	for i := range indices {
		indices[i] = i
	}
	sort.Slice(indices, func(i, j int) bool {
		return probs[indices[i]] > probs[indices[j]]
	})

	cumsum := 0.0
	for i, idx := range indices {
		cumsum += probs[idx]
		if cumsum > float64(p) {
			for _, idx := range indices[i+1:] {
				t[idx] = math.NaN()
			}
			break
		}
	}

	// Print first 5 values after sorting by probability
	var topFive []float64
	for i := 0; i < 5 && i < len(indices); i++ {
		topFive = append(topFive, t[indices[i]])
	}
	fmt.Printf("t[:5]: %v\n", topFive)
	return t, nil
}

type MinP float32

func (p MinP) Sample(t []float64) ([]float64, error) {
	probs, err := computeSoftmax(t)
	fmt.Printf("probs: %v\n", probs[:5])
	if err != nil {
		return nil, err
	}
	copied := make([]float64, len(t))
	copy(copied, probs)
	sort.Slice(copied, func(i, j int) bool { return copied[i] > copied[j] })
	fmt.Printf("copied: %v\n", copied[:5])

	maxProb := floats.Max(probs)
	pThreshold := float64(p) * maxProb
	fmt.Printf("pThreshold: %v\n", pThreshold)

	for i := range probs {
		if probs[i] < pThreshold {
			t[i] = math.NaN()
		}
	}

	return t, nil
}

type weighed struct{}

func Weighed() Sampler {
	return weighed{}
}

func (s weighed) Sample(t []float64) ([]float64, error) {
	logits := make([]float64, 0, len(t))
	indices := make([]int, 0, len(t))
	for i, logit := range t {
		if !math.IsNaN(logit) {
			logits = append(logits, logit)
			indices = append(indices, i)
		}
	}

	if len(logits) == 0 {
		return nil, errors.New("no valid tokens found")
	}

	w := sampleuv.NewWeighted(logits, nil)
	if v, ok := w.Take(); ok {
		originalIndex := indices[v]
		return []float64{float64(originalIndex)}, nil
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
