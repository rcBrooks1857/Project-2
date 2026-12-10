#ifndef TENSOR_H
#define TENSOR_H

#include <iostream>
#include <vector>
#include <stdexcept>
#include <cstddef>

template <typename T>
class Tensor {
private:
    std::vector<std::size_t> shape_;
    std::vector<T> data_;

public:
    // Tensor Setup and Indexing
    Tensor();
    Tensor(const std::vector<std::size_t>& shape);

    std::size_t ndim() const;
    std::size_t size() const;
    const std::vector<std::size_t>& shape() const;

    T& at(const std::vector<std::size_t>& indices);
    const T& at(const std::vector<std::size_t>& indices) const;

    // Tensor Operations
    Tensor<T> operator+(const Tensor<T>& other) const;
    Tensor<T> operator-(const Tensor<T>& other) const;
    Tensor<T> operator*(const Tensor<T>& other) const;
    Tensor<T> matmul(const Tensor<T>& other) const;

    T sum() const;
    double mean() const;

    // Reshaping and Information
    void reshape(const std::vector<std::size_t>& newShape);
    void flatten();
    void printInfo() const;
};

// Template implementations
#include "Tensor.tpp"

#endif