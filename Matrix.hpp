#pragma once

#include <cstddef>
#include <vector>

class Matrix {
	public:
		size_t rows, cols;
    std::vector<float> data;

		Matrix(size_t r, size_t c);

		float operator()(size_t r, size_t c) const;
		float& operator()(size_t r, size_t c);
		Matrix operator+(const Matrix& other) const;
		Matrix operator*(const Matrix& other) const;

		Matrix transpose() const;
		Matrix relu() const;
		Matrix sigmoid() const;

		void print() const;

    void randomizer(float scale = 0.0f);
};
