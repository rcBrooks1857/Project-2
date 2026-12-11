///person 3

#ifndef MODELIO_H
#define MODELIO_H

#include "MLP.h"
#include "Tensor.h"
#include <map>
#include <string>

//Collect weights&bias from MLP

std::map<std::string, Tensor<double>> collectParameters(
    const MLP& model);

//save para to a file

void saveParameters(
    const std::map<std::string, Tensor<double>>& parameters,
    const std::string& filename);


//load from that file

std::map<std::string, Tensor<double>> loadParameters(
    const std::string& filename);


//assign the parameter to the MLP

void assignParameters(
    MLP& model,
    const std::map<std::string, Tensor<double>>& parameters);

#endif
