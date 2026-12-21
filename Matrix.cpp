#include "Matrix.hpp"


#include <iostream>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <random>

Matrix::Matrix(size_t r, size_t c) : rows(r), cols(c), data(r * c, 0.0f) {}

// Overload () to access elements like mat(r, c)
float& Matrix::operator()(size_t r, size_t c) {
	return data[r * cols + c];
}

float Matrix::operator()(size_t r, size_t c) const {
	return data[r * cols + c];
}

Matrix Matrix::operator+(const Matrix& other) const {
	if (rows != other.rows || cols != other.cols)
		throw std::invalid_argument("Incompatible matrix dimensions");

	Matrix sum(rows, cols);

	for (size_t i = 0; i < data.size(); ++i) {
			sum.data[i] = data[i] + other.data[i];
	}
	return sum;
}

Matrix Matrix::operator*(const Matrix& other) const {
	if (cols != other.rows) {
		throw std::invalid_argument("Incompatible matrix dimensions");
	}

	Matrix result(rows, other.cols);

	// Loop over each row of THIS matrix (i)
	for (size_t i = 0; i < rows; ++i) {
		// Loop over each column of the OTHER matrix (j)
		for (size_t j = 0; j < cols; ++j) {
			float val = (*this)(i, j);
			// Dot product along the shared dimension (k)
			for (size_t k = 0; k < other.cols; ++k) {
				// (*this)(i, k) accesses A(i, k); other(k, j) accesses B(k, j)
				result(i, k) += val * other(j, k);
			}
		}
	}

	return result;
}

Matrix Matrix::transpose() const {
	Matrix transposed(cols, rows);

	for(size_t i = 0; i < rows; ++i) {
		for (size_t j = 0; j < cols; ++j) {
			transposed(j, i) = (*this)(i, j);
		}
	}

	return transposed;
}

Matrix Matrix::relu() const {
	Matrix result(rows, cols);

	for (size_t i = 0; i < data.size(); ++i) {
		result.data[i] = std::max(0.0f, data[i]);
	}

	return result;
}

Matrix Matrix::sigmoid() const {
	Matrix result(rows, cols);

	for (size_t i = 0; i < data.size(); ++i) {
		result.data[i] = 1.0f / (1.0f + std::exp(-1.0f * data[i]));
	}

	return result;
}

void Matrix::randomizer(float scale) {
  static std::random_device rd;
  static std::mt19937 gen(rd());

  float std_dev = (scale > 0.0f) ? scale : std::sqrt(2.0f / static_cast<float>(rows));

  std::normal_distribution<float> dist(0.0f, std_dev);

  for (size_t i = 0; i < data.size(); ++i) {
    data[i] = dist(gen);
  }
}

void Matrix::print() const {
	for (size_t i = 0; i < rows; ++i) {
		for (size_t j = 0; j < cols; ++j) {
			std::cout << (*this)(i, j) << "\t";
		}
		std::cout << "\n";
	}
}
