#include "Tensor.h"
#include "MLP.h"
#include "Linear.h"
#include "ReLU.h"
#include "Inference.h"
#include "ModelIO.h"

#include <iostream>
#include <memory>
#include <cstdlib>
#include <exception>

int main(){

    try{

        std::srand(42);

        const std::size_t N = 100;
        const std::size_t B = 16;

        // Construct the original MLP
        MLP model;

        model.addLayer(
            std::unique_ptr<Layer>(new Linear(3072, 128)));

        model.addLayer(
            std::unique_ptr<Layer>(new ReLU()));

        model.addLayer(
            std::unique_ptr<Layer>(new Linear(128, 5)));
        
        std::cout << "MLP architecture: 3072 -> 128 -> 5\n";
        std::cout << "Number of images: " << N << "\n";
        std::cout << "Batch size: " << B << "\n";

        // Generate simulated RGB images
        SimulatedData data = generateSimulatedData(N, 42);

        // Evaluate original model
        double accuracy = evaluateAccuracy(
            model, data.images, data.labels, B);

        std::cout << "Original model accuracy: "
                  << accuracy * 100 << "%\n";

        // Save model parameters
        auto parameters = collectParameters(model);

        saveParameters(parameters, "model.txt");

        std::cout << "Model saved successfully.\n";

        // Construct a second MLP
       MLP loadedModel;

        loadedModel.addLayer(
            std::unique_ptr<Layer>(new Linear(3072, 128)));

        loadedModel.addLayer(
            std::unique_ptr<Layer>(new ReLU()));

        loadedModel.addLayer(
            std::unique_ptr<Layer>(new Linear(128, 5)));

        // Load saved parameters
        auto loadedParameters = loadParameters("model.txt");

        assignParameters(loadedModel, loadedParameters);

        std::cout << "Model loaded successfully.\n";

        // Evaluate loaded model
        double loadedAccuracy = evaluateAccuracy(
            loadedModel, data.images, data.labels, B);

        std::cout << "Loaded model accuracy: "
                  << loadedAccuracy * 100 << "%\n";

        if(accuracy == loadedAccuracy){
            std::cout << "Model accuracies match.\n";
        }
        else{
            std::cout << "Model accuracies do not match.\n";
            return 1;
        }

    }
    catch(const std::exception& error){

        std::cerr << "Error: " << error.what() << "\n";

        return 1;
    }

    return 0;
}