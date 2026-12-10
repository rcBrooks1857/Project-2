#ifndef INFERENCE_H
#define INFERENCE_H

#include "Tensor.h"

class MLP;

struct SimulatedData {
    Tensor<double> images;
    Tensor<int> labels;
};

// Make random images and labels
SimulatedData generateSimulatedData(std::size_t imageCount, unsigned int seed);

// Run the model in batches and return the fraction it got right
double evaluateAccuracy(MLP& model, const Tensor<double>& images,
                        const Tensor<int>& labels, std::size_t batchSize);

#endif