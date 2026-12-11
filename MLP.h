#ifndef MLP_H
#define MLP_H
#include "Layer.h"
#include <vector>
#include <memory>

class MLP{
    private:
        std::vector<std::unique_ptr<Layer>> layers;
        
    
    public:
        void addLayer(std::unique_ptr<Layer> layer);
        Tensor<double> forward(const Tensor<double>& inout);
       
        ///person 3 
        const std::vector<std::unique_ptr<Layer>>& getLayers() const;
};

#endif