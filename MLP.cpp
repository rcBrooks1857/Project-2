#include "MLP.h"
#include <utility>
#include <stdexcept>

                   //smart pointer to either layer
void MLP::addLayer(std::unique_ptr<Layer> layer){
    if(layer==nullptr){
        throw std::invalid_argument("invalid layer");
    }

    layers.push_back(std::move(layer));
}       //vector owns the layer

Tensor<double> MLP::forward(const Tensor<double>& input){
    Tensor<double> output=input;        //copy

    for(const auto& layer: layers){         
        output=layer->forward(output);      //calls the class's function
    }
    return output;
}

////person 3
const std::vector<std::unique_ptr<Layer>>& MLP::getLayers() const{
    return layers;
}