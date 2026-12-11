#ifndef LAYER_H
#define LAYER_H
#include "Tensor.h"

class Layer{
    public:
        virtual Tensor<double> forward(
            const Tensor<double>& input)=0;     //pure virtual
                                                //forward function
            virtual ~Layer()=default;
        };

#endif