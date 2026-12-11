#include "Inference.h"
#include "MLP.h"

#include <random>

SimulatedData generateSimulatedData(std::size_t imageCount, unsigned int seed) {
    SimulatedData data{
        Tensor<double>({imageCount, 3, 32, 32}),
        Tensor<int>({imageCount, 1})
    };

    std::mt19937 generator(seed);
    std::uniform_real_distribution<double> pixel(0.0, 1.0);
    std::uniform_int_distribution<int> label(0, 4);

    for (std::size_t i = 0; i < imageCount; ++i) {
        data.labels.at({i, 0}) = label(generator);

        for (std::size_t channel = 0; channel < 3; ++channel) {
            for (std::size_t row = 0; row < 32; ++row) {
                for (std::size_t col = 0; col < 32; ++col) {
                    data.images.at({i, channel, row, col}) = pixel(generator);
                }
            }
        }
    }

    return data;
}

double evaluateAccuracy(MLP& model, const Tensor<double>& images,
                        const Tensor<int>& labels, std::size_t batchSize) {
    const auto& shape = images.shape();
    if (shape.size() != 4 || shape[1] != 3 || shape[2] != 32 || shape[3] != 32) {
        throw std::invalid_argument("Images must have shape [N, 3, 32, 32]");
    }

    std::size_t imageCount = shape[0];
    if (batchSize == 0 || batchSize > imageCount) {
        throw std::invalid_argument("Batch size must be between 1 and N");
    }
    if (labels.shape() != std::vector<std::size_t>{imageCount, 1}) {
        throw std::invalid_argument("Labels must have shape [N, 1]");
    }

    std::size_t correct = 0;

    for (std::size_t start = 0; start < imageCount;) {
        // The last batch might have fewer images.
        std::size_t count = batchSize;
        if (count > imageCount - start) {
            count = imageCount - start;
        }

        Tensor<double> batch({count, 3 * 32 * 32});

        // Copy each image into one row of the batch.
        for (std::size_t i = 0; i < count; ++i) {
            std::size_t feature = 0;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                for (std::size_t row = 0; row < 32; ++row) {
                    for (std::size_t col = 0; col < 32; ++col) {
                        batch.at({i, feature}) = images.at({start + i, channel, row, col});
                        ++feature;
                    }
                }
            }
        }

        Tensor<double> scores = model.forward(batch);
        if (scores.shape() != std::vector<std::size_t>{count, 5}) {
            throw std::invalid_argument("Model scores must have shape [B, 5]");
        }

        for (std::size_t i = 0; i < count; ++i) {
            // Find the class with the highest score.
            std::size_t best = 0;
            for (std::size_t c = 1; c < 5; ++c) {
                if (scores.at({i, c}) > scores.at({i, best})) {
                    best = c;
                }
            }

            int actual = labels.at({start + i, 0});
            if (actual < 0 || actual > 4) {
                throw std::invalid_argument("Labels must be between 0 and 4");
            }
            if (static_cast<int>(best) == actual) {
                ++correct;
            }
        }

        start += count;
    }

    return static_cast<double>(correct) / imageCount;
}