#ifndef LINEAR_H
#define LINEAR_H
#include "Layer.h"

class Linear: public Layer{
    private:
        Tensor<double> weights;         //save and use variables
        Tensor<double> bias;            

    public:
                        //dimensions for the layer
        Linear(std::size_t inputSize, std::size_t outputSize);

        Tensor<double> forward(
                const Tensor<double>& input) override;

};
#endif