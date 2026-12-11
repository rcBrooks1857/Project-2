///person 3

#ifndef MODELIO_H
#define MODELIO_H

#include "MLP.h"
#include "Tensor.h"
#include <map>
#include <string>


std::map<std::string, Tensor<double>> collectParameters(const MLP& model); //Collect weights&bias from MLP



void saveParameters(const std::map<std::string, Tensor<double>>& parameters,const std::string& filename);//save para to a file



std::map<std::string, Tensor<double>> loadParameters(const std::string& filename); //load from that file





void assignParameters(MLP& model,const std::map<std::string, Tensor<double>>& parameters); //assign the parameter to the MLP

#endif
