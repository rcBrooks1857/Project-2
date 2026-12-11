#include <cstdlib>
#include "Linear.h"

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