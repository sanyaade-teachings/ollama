package sample

import (
	"gonum.org/v1/gonum/floats"
)

type cpuSample struct{}

func CPU() Sampler {
	return cpuSample{}
}

func (cpuSample) Sample(t []float64) ([]float64, error) {
	sumLogits := floats.Sum(t)
	if sumLogits == 0 {
		return t, nil
	}

	floats.Scale(1.0/sumLogits, t)
	return t, nil
}
