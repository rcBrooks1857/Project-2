#include "ReLU.h"
#include <algorithm>

Tensor<double ReLU::forward(const Tensor<double& input){
    Tensor<double> output=input;                //create a copy

    std::vector<std::size_t> originalShape=input.shape();       //save original shape
    output.flatten();       //flatten to be able to iterate 

    for (std:;size_t i=0; i<output.size(); i++){
        if (output.at({i}) < 0){        //return larger value
            output.at({i} = 0);
        }
        output.reshape(originalShape);  //fix shape
        return output;
    }
}