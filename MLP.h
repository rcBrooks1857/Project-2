#ifndef MLP_H
#define MLP_H
#include "Layer.h"
#include <vector>
#include <memory>

class MLP{
    private:
        std::vector<std::unique_ptr<Layer>> layers;
        Tensor<double> forward(const Tensor<double>& inout);
};

#endif