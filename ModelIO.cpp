#include "ModelIO.h"
#include "Linear.h"
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>

std::map<std::string, Tensor<double>> collectParameters(
    const MLP& model){

        std::map<std::string, Tensor<double>> parameters;

        const auto& layers = model.getLayers();

        for(std::size_t i =0; i < layers.size(); i++){

            const Linear* linear = 
            dynamic_cast<const Linear*>(layers[i].get());

            if (linear != nullptr){

                std::string name = "layer" + std::to_string(i);

                parameters[name + ".weight"] = linear->getWeights();
                parameters[name + ".bias"] = linear->getBias();
            }
        }
        return parameters;
    }
void saveParameters(
    const std::map<std::string, Tensor<double>>& parameters,
    const std::string& filename){

        std::ofstream file(filename);

        if (!file.is_open()){
            throw std::runtime_error("Unable to open file: " + filename);
        }

        file << std::setprecision(
            std::numeric_limits<double>::max_digits10);
        
        file << parameters.size() << "\n";

        for(const auto& parameter : parameters){

            const std::string& name = parameter.first;
            const Tensor<double>& tensor = parameter.second;
            
            file << name << "\n";
            file << tensor.ndim() << "\n"; ///save parameter name and dimensions
            
            for(std::size_t dimension : tensor.shape()){
                file << dimension << " ";///save tensor shape
            }

            file << "\n";

            Tensor<double> flattened = tensor;
            flattened.flatten(); //copy and flatten

            for(std::size_t i = 0; i < flattened.size(); i++){
                file << flattened.at({i}) << " ";
            }

            file << "\n";
        }

        file.close();

        if(!file){
            throw std::runtime_error("Error writing file: " + filename);
        }
    }
std::map<std::string, Tensor<double>> loadParameters(
    const std::string& filename){

    std::ifstream file(filename);

    if (!file.is_open()){
        throw std::runtime_error("Unable to open file: " + filename);
    }

    std::map<std::string, Tensor<double>> parameters;

    
    long long parameterCount;// Read the number of parameters

    if (!(file >> parameterCount) || parameterCount < 0){
        throw std::runtime_error("Invalid parameter count");
    }

    for (long long i = 0; i < parameterCount; i++){

        std::string name;
        long long dimensions;

        
        if (!(file >> name >> dimensions)){
            throw std::runtime_error("Invalid parameter header");// Read parameter name and dimensions
        }

        if (dimensions != 1 && dimensions != 2){
            throw std::runtime_error("Invalid Tensor dimensions");
        }

        
        std::vector<std::size_t> shape(dimensions);
        std::size_t totalSize = 1;// Read the original Tensor shape

        for (std::size_t j = 0; j < shape.size(); j++){

            long long dimension;

            if (!(file >> dimension) || dimension <= 0){
                throw std::runtime_error("Invalid Tensor shape");
            }

            if (static_cast<unsigned long long>(dimension) >
                std::numeric_limits<std::size_t>::max() / totalSize){
                throw std::runtime_error("Tensor size overflow");
            }

            shape[j] = static_cast<std::size_t>(dimension);
            totalSize *= shape[j];
        }

        
        Tensor<double> tensor(shape);
        tensor.flatten();// Construct and flatten the Tensor

       
        for (std::size_t j = 0; j < tensor.size(); j++){
            if (!(file >> tensor.at({j}))){
                throw std::runtime_error("Invalid Tensor values: " + name);
            }
        } // Read every Tensor value

        
        tensor.reshape(shape);// Restore the original shape

        
        if (parameters.count(name) != 0){
            throw std::runtime_error("Duplicate parameter: " + name);
        }// Reject duplicate parameter names

        parameters[name] = tensor;
    }

    // Check for unexpected additional data
    std::string extra;

    if (file >> extra){
        throw std::runtime_error("Unexpected data in model file");
    }

    if (file.bad()){
        throw std::runtime_error("Error reading file: " + filename);
    }

    return parameters;
}

void assignParameters(
    MLP& model,
    const std::map<std::string, Tensor<double>>& parameters){
    const auto& layers = model.getLayers();

    for(std::size_t i = 0; i < layers.size(); i++){ ///check parameters before touching model
        Linear* linear = 
        dynamic_cast<Linear*>(layers[i].get());

        if (linear != nullptr){

            std::string name = "layer" + std::to_string(i);
            auto weight = parameters.find(name + ".weight");
            auto bias = parameters.find(name + ".bias");

            if (weight == parameters. end() || bias == parameters.end()){ //check for missing info
                throw std::runtime_error(
                    "Missing parameters for " + name);
            }

            if (bias->second.shape() != linear->getBias().shape()){///check for wrong shapes
                throw std::invalid_argument("Incompatible bias shape for " + name);
            }
        }
    }
    for (std::size_t i = 0; i <layers.size(); i++){///assign after verified

        Linear* linear = dynamic_cast<Linear*>(layers[i].get());

        if (linear != nullptr){

            std::string name = "layer" + std::to_string(i);

            linear->setWeights(parameters.at(name + ".weight"));
            linear->setBias(parameters.at(name + ".bias"));
        }
    }
}




