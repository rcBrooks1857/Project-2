# Project-2
# Project 2 - Building an MLP Using Tensors

## Description

This project builds upon our Tensor class from Project 1 to create
a Multi-Layer Perceptron (MLP) that classifies randomly generated
RGB images into five classes.

The project includes matrix multiplication, broadcasting, Linear
and ReLU layers, batch inference, accuracy calculation, and model
parameter saving and loading.

## Compile and Run

Compile the main program:

```bash
g++ -std=c++11 -Wall -Wextra main.cpp Linear.cpp ReLU.cpp MLP.cpp Inference.cpp ModelIO.cpp -o mlp
```

Run the program:

```bash
./mlp
```

## Testing

Compile the tests:

```bash
g++ -std=c++11 -Wall -Wextra test.cpp Linear.cpp ReLU.cpp MLP.cpp Inference.cpp ModelIO.cpp -o tests
```

Run the tests:

```bash
./tests
```

The tests cover Tensor operations, neural network layers, MLP
functionality, batch inference, model saving and loading, and
error handling.

## Notes

- The default architecture is 3072 -> 128 -> 5.
- The program generates 100 images with a batch size of 16.
- Model parameters are saved to model.txt.
- Expected accuracy is approximately 20% since the model is
  not trained and the data is randomly generated.
