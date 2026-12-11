#include "Tensor.h"
#include "ModelIO.h"
#include "MLP.h"
#include "Linear.h"
#include "ReLU.h"
#include "Inference.h"

#include <iostream>
#include <fstream>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <cassert>

void testPerson1Tensor() {
    Tensor<int> input({2, 2});
    input.at({0, 0}) = 1;
    input.at({0, 1}) = 2;
    input.at({1, 0}) = 3;
    input.at({1, 1}) = 4;

    Tensor<int> weights({2, 1});
    weights.at({0, 0}) = 5;
    weights.at({1, 0}) = 6;

    Tensor<int> result = input.matmul(weights);
    assert(result.shape()[0] == 2 && result.shape()[1] == 1);
    assert(result.at({0, 0}) == 17);
    assert(result.at({1, 0}) == 39);

    Tensor<int> bias({2});
    bias.at({0}) = 10;
    bias.at({1}) = 20;

    Tensor<int> added = input + bias;
    assert(added.at({0, 0}) == 11 && added.at({0, 1}) == 22);
    assert(added.at({1, 0}) == 13 && added.at({1, 1}) == 24);

    bool caughtError = false;
    try {
        input.matmul(Tensor<int>({3, 1}));
    } catch (const std::invalid_argument&) {
        caughtError = true;
    }
    assert(caughtError);
}

void testModelIO(){ ///person 3

    
    MLP original; // Construct the original model

    original.addLayer(
        std::unique_ptr<Layer>(new Linear(3, 4)));

    original.addLayer(
        std::unique_ptr<Layer>(new ReLU()));

    original.addLayer(
        std::unique_ptr<Layer>(new Linear(4, 2)));

    
    Tensor<double> input({2, 3}); // Create a sample input

    input.at({0, 0}) = 1.0;
    input.at({0, 1}) = 2.0;
    input.at({0, 2}) = 3.0;

    input.at({1, 0}) = 4.0;
    input.at({1, 1}) = 5.0;
    input.at({1, 2}) = 6.0;

    
    auto parameters = collectParameters(original);// Collect original parameters

    assert(parameters.size() == 4);

    assert(parameters.count("layer0.weight") == 1);
    assert(parameters.count("layer0.bias") == 1);
    assert(parameters.count("layer2.weight") == 1);
    assert(parameters.count("layer2.bias") == 1);

    
    parameters.at("layer0.weight").at({0, 0}) = 0.12345678901234567; // Set known parameters for test

    assignParameters(original, parameters);

    
    Tensor<double> originalOutput = original.forward(input); // Run original


    saveParameters(parameters, "test_model.txt"); // Save and reload

    auto loadedParameters = loadParameters("test_model.txt");

    assert(parameters.size() == loadedParameters.size());

    for (const auto& parameter : parameters){ // Verify every saved parameter

        assert(loadedParameters.count(parameter.first) == 1);

        Tensor<double> expected = parameter.second;
        Tensor<double> actual =
            loadedParameters.at(parameter.first);

        assert(expected.shape() == actual.shape());

        expected.flatten();
        actual.flatten();

        for (std::size_t i = 0; i < expected.size(); i++){
            assert(expected.at({i}) == actual.at({i}));
        }
    }

    MLP loaded;     // Construct another model with the same architecture


    loaded.addLayer(
        std::unique_ptr<Layer>(new Linear(3, 4)));

    loaded.addLayer(
        std::unique_ptr<Layer>(new ReLU()));

    loaded.addLayer(
        std::unique_ptr<Layer>(new Linear(4, 2)));

    assignParameters(loaded, loadedParameters);

    Tensor<double> loadedOutput = loaded.forward(input);     // Compare model outputs

    assert(originalOutput.shape() == loadedOutput.shape());

    originalOutput.flatten();
    loadedOutput.flatten();

    for (std::size_t i = 0; i < originalOutput.size(); i++){
        assert(originalOutput.at({i}) == loadedOutput.at({i}));
    }

    std::remove("test_model.txt");

    std::cout << "Model saving and loading tests passed.\n";
}

void testModelIOErrors(){ ///person 3

    MLP model;

    model.addLayer(
        std::unique_ptr<Layer>(new Linear(3, 2)));

    auto parameters = collectParameters(model);

    auto missing = parameters;    // Test missing parameters
    missing.erase("layer0.bias");

    bool caughtError = false;

    try{
        assignParameters(model, missing);
    }
    catch(const std::runtime_error&){
        caughtError = true;
    }

    assert(caughtError);

    auto incompatible = parameters;     // Test incompatible weight shape

    incompatible["layer0.weight"] =
        Tensor<double>({5, 5});

    caughtError = false;

    try{
        assignParameters(model, incompatible);
    }
    catch(const std::invalid_argument&){
        caughtError = true;
    }

    assert(caughtError);

    incompatible = parameters;     // Test incompatible bias shape

    incompatible["layer0.bias"] =
        Tensor<double>({5});

    caughtError = false;

    try{
        assignParameters(model, incompatible);
    }
    catch(const std::invalid_argument&){
        caughtError = true;
    }

    assert(caughtError);

    caughtError = false;     // Test nonexistent file

    try{
        loadParameters("nonexistent_model.txt");
    }
    catch(const std::runtime_error&){
        caughtError = true;
    }

    assert(caughtError);

    std::ofstream file("invalid_model.txt");     // Create a corrupted model file

    file << "1\n";
    file << "layer0.weight\n";
    file << "2\n";
    file << "3 2\n";
    file << "1.0 2.0\n";

    file.close();

    caughtError = false;     // Test missing Tensor values

    try{
        loadParameters("invalid_model.txt");
    }
    catch(const std::runtime_error&){
        caughtError = true;
    }

    assert(caughtError);

    std::remove("invalid_model.txt");

    std::cout << "Model I/O error tests passed.\n";
}

//person 2
void testLayersAndMLP(){

    //test constructors, weight/bias, and forward()
    //checks for a correct answer to Y=WX+b
    Linear linear(2, 2);

    Tensor<double> weights({2, 2});
    Tensor<double> bias({2});

    weights.at({0, 0}) = 1;
    weights.at({0, 1}) = -1;
    weights.at({1, 0}) = 2;
    weights.at({1, 1}) = -2;

    bias.at({0}) = 1;
    bias.at({1}) = -1;

    linear.setWeights(weights);
    linear.setBias(bias);

    Tensor<double> input({1, 2});

    input.at({0, 0}) = 2;
    input.at({0, 1}) = 3;

    Tensor<double> output = linear.forward(input);

    assert(output.at({0, 0}) == 9);
    assert(output.at({0, 1}) == -9);

    //tests that negatives are set to 0
    ReLU relu;

    output = relu.forward(output);

    assert(output.at({0, 0}) == 9);
    assert(output.at({0, 1}) == 0);

    // Test a complete MLP
    //passes the output into the next layer
    MLP model;

    model.addLayer(
        std::unique_ptr<Layer>(new Linear(2, 2)));

    model.addLayer(
        std::unique_ptr<Layer>(new ReLU()));

    auto parameters = collectParameters(model);

    parameters["layer0.weight"] = weights;
    parameters["layer0.bias"] = bias;

    assignParameters(model, parameters);

    output = model.forward(input);

    assert(output.ndim() == 2);
    assert(output.shape()[0] == 1);
    assert(output.shape()[1] == 2);

    assert(output.at({0, 0}) == 9);
    assert(output.at({0, 1}) == 0);

    std::cout << "Linear, ReLU and MLP tests passed.\n";
}

void testBatchInference(){

    MLP model;

    model.addLayer(
        std::unique_ptr<Layer>(new Linear(3072, 5)));

    auto parameters = collectParameters(model);

    Tensor<double> weights({3072, 5});
    Tensor<double> bias({5});

    bias.at({2}) = 1.0;     // Force the model to always predict class 2


    parameters["layer0.weight"] = weights;
    parameters["layer0.bias"] = bias;

    assignParameters(model, parameters);

    SimulatedData data = generateSimulatedData(5, 42);

    data.labels.at({0, 0}) = 2;
    data.labels.at({1, 0}) = 0;
    data.labels.at({2, 0}) = 2;
    data.labels.at({3, 0}) = 1;
    data.labels.at({4, 0}) = 2;

    double accuracy = evaluateAccuracy(
        model, data.images, data.labels, 2);     // Three correct predictions out of five

    assert(accuracy == 0.6);

    assert(evaluateAccuracy(
        model, data.images, data.labels, 1) == 0.6);     // Test different batch sizes


    assert(evaluateAccuracy(
        model, data.images, data.labels, 5) == 0.6);

    bool caughtError = false;     // Test invalid batch size

    try{
        evaluateAccuracy(
            model, data.images, data.labels, 0);
    }
    catch(const std::invalid_argument&){
        caughtError = true;
    }

    assert(caughtError);

    std::cout << "Batch inference tests passed.\n";
}

int main(){

    testPerson1Tensor();

    std::cout << "Tensor operation tests passed.\n";

    testLayersAndMLP();

    testBatchInference();

    testModelIO();

    testModelIOErrors();

    std::cout << "\nAll tests passed successfully!\n";

    return 0;
}