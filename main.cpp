#include "Matrix.hpp"
#include <iostream>

int main() {
    // Input: 1 sample with 3 features
    Matrix X(1, 3);
    X(0, 0) = 0.5f; X(0, 1) = -1.2f; X(0, 2) = 0.8f;

    // Layer 1: 3 -> 4 (He-initialized random weights, zero biases)
    Matrix W1(3, 4);
    W1.randomizer();
    Matrix b1(1, 4);

    // Layer 2: 4 -> 2
    Matrix W2(4, 2);
    W2.randomizer();
    Matrix b2(1, 2);

    // Forward Pass: Input -> Hidden (ReLU) -> Output (Sigmoid)
    Matrix H = ((X * W1) + b1).relu();
    Matrix Y = ((H * W2) + b2).sigmoid();

    std::cout << "Randomly Initialized W1 (3x4):\n";
    W1.print();

    std::cout << "\n2-Layer Network Prediction Y (1x2):\n";
    Y.print();

    return 0;
}
