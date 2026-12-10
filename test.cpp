#include "Tensor.h"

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