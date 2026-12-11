#include <cstdlib>
#include "Linear.h"
#include <stdexcept>

Linear::Linear(std::size_t inputSize, std::size_t outputSize)
                : weights({inputSize, outputSize}), bias({outputSize}){

    for (std::size_t i=0; i<inputSize; i++){
        for (std::size_t j=0; j<outputSize; j++){
            double randomValue=static_cast<double>(std::rand())/RAND_MAX;

            weights.at({i,j})=randomValue*0.2-0.10;
        }                                   //scale the random number
                                            //for a better range for the multiple layers
    }  
    for (std::size_t j=0; j<outputSize; j++) {
        bias.at({j})=0.0;
    }
}

Tensor<double> Linear::forward(const Tensor<double>& input){
    Tensor<double> output=input.matmul(weights);            //mutiply input T by weight T
    output=output+bias;     //put bias on every row in the tensor

    return output;
}


///////Person 3
const Tensor<double>& Linear::getWeights() const{
    return weights;
}

const Tensor<double>& Linear::getBias() const{
    return bias;
}

void Linear::setWeights(const Tensor<double>& newWeights){
    if (newWeights.shape() != weights.shape()){
        throw std::invalid_argument("Incompatible weight shape");
    }

    weights = newWeights;
}
void Linear::setBias(const Tensor<double>& newBias){
    if (newBias.shape() != bias.shape()){
        throw std::invalid_argument("Incompatible bias shape");
    }
    bias = newBias;
}

