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

            /////Person 3
        const Tensor<double>& getWeights() const;
        const Tensor<double>& getBias() const; //parameter getters

        void setWeights(const Tensor<double>& newWeights);
        void setBias(const Tensor<double>& newBias); //parameter setters
        
};
#endif