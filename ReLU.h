#ifndef RELU_H
#define RELU_H
#include "Layer.h"

class ReLU: public Layer{
    public:
        Tensor <double> forward(
                    const Tensor<double>& input) override;
};

#endif

