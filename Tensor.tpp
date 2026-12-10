template <typename T>
Tensor<T>::Tensor() = default;

template <typename T>
Tensor<T>::Tensor(const std::vector<std::size_t>& shape) : shape_(shape) {
    if (shape_.empty()) {
        return;
    }

    std::size_t totalSize = 1;
    for (std::size_t dimension : shape_) {
        if (dimension == 0) {
            throw std::invalid_argument("Wrong dimensions");
        }
        if (totalSize > data_.max_size() / dimension) {
            throw std::length_error("Wrong size");
        }
        totalSize *= dimension;
    }

    data_.resize(totalSize);
}

template <typename T>
std::size_t Tensor<T>::ndim() const {
    return shape_.size();
}

template <typename T>
std::size_t Tensor<T>::size() const {
    return data_.size();
}

template <typename T>
const std::vector<std::size_t>& Tensor<T>::shape() const {
    return shape_;
}

template <typename T>
T& Tensor<T>::at(const std::vector<std::size_t>& indices) {
    if (indices.size() != shape_.size()) {
        throw std::out_of_range("wrong number");
    }

    std::size_t offset = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= shape_[i]) {
            throw std::out_of_range("Index range error");
        }
        offset = offset * shape_[i] + indices[i];
    }

    if (offset >= data_.size()) {
        throw std::out_of_range("Index range error");
    }
    return data_[offset];
}

template <typename T>
const T& Tensor<T>::at(const std::vector<std::size_t>& indices) const {
    if (indices.size() != shape_.size()) {
        throw std::out_of_range("wrong value");
    }

    std::size_t offset = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        if (indices[i] >= shape_[i]) {
            throw std::out_of_range("Index range error");
        }
        offset = offset * shape_[i] + indices[i];
    }

    if (offset >= data_.size()) {
        throw std::out_of_range("Index range error");
    }
    return data_[offset];
}

template <typename T>
Tensor<T> Tensor<T>::operator+(const Tensor<T>& other) const {
    if (shape_ == other.shape_) {
        Tensor<T> result(shape_);
        for (std::size_t i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] + other.data_[i];
        }
        return result;
    }

    if (ndim() != 2 || other.ndim() != 1 || shape_[1] != other.shape_[0]) {
        throw std::invalid_argument("Incompatible shapes for tensor addition");
    }

    Tensor<T> result(shape_);
    const std::size_t columns = shape_[1];
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] + other.data_[i % columns];
    }
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::operator-(const Tensor<T>& other) const {
    if (shape_ != other.shape_) {
        throw std::invalid_argument("Tensor shapes must match");
    }

    Tensor<T> result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] - other.data_[i];
    }
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::operator*(const Tensor<T>& other) const {
    if (shape_ != other.shape_) {
        throw std::invalid_argument("Tensor shapes must match");
    }

    Tensor<T> result(shape_);
    for (std::size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] * other.data_[i];
    }
    return result;
}

template <typename T>
Tensor<T> Tensor<T>::matmul(const Tensor<T>& other) const {
    if (ndim() != 2 || other.ndim() != 2 || shape_[1] != other.shape_[0]) {
        throw std::invalid_argument("matmul requires two compatible 2D tensors");
    }

    const std::size_t rows = shape_[0];
    const std::size_t inner = shape_[1];
    const std::size_t columns = other.shape_[1];
    Tensor<T> result({rows, columns});

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < columns; ++col) {
            T total{};
            for (std::size_t k = 0; k < inner; ++k) {
                total += data_[row * inner + k] * other.data_[k * columns + col];
            }
            result.data_[row * columns + col] = total;
        }
    }
    return result;
}

template <typename T>
T Tensor<T>::sum() const {
    T total{};
    for (std::size_t i = 0; i < data_.size(); ++i) {
        total += data_[i];
    }
    return total;
}

template <typename T>
double Tensor<T>::mean() const {
    if (data_.empty()) {
        throw std::invalid_argument("Cannot take the mean of an empty tensor");
    }

    double total = 0.0;
    for (std::size_t i = 0; i < data_.size(); ++i) {
        total += data_[i];
    }
    return total / data_.size();
}

template <typename T>
void Tensor<T>::reshape(const std::vector<std::size_t>& newShape) {
    std::size_t newSize = 1;
    for (std::size_t dimension : newShape) {
        newSize *= dimension;
    }

    if (newSize != data_.size()) {
        throw std::invalid_argument("Reshape failed: wrong element count.");
    }
    shape_ = newShape;
}

template <typename T>
void Tensor<T>::flatten() {
    reshape({data_.size()});
}

template <typename T>
void Tensor<T>::printInfo() const {
    std::cout << "Shape: [";
    for (std::size_t i = 0; i < shape_.size(); ++i) {
        std::cout << shape_[i] << " ";
    }
    std::cout << "]" << std::endl;
    std::cout << "Dimensions: " << ndim() << std::endl;
    std::cout << "Elements: " << size() << std::endl;
}