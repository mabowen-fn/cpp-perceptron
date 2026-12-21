#pragma once

#include <memory>
#include <vector>
#include <functional>

struct Value;
using valuePtr = std::shared_ptr<value>;

struct Value: public std::enable_shared_from_this<Value> {
  float data;
  float grad = 0.0f;
  std::vector<ValuePtr> prev;
  std::function<void> backward_fn = []() {};

  // create heap allocated valuePtr node cleanly
  Value(float data, std::vector<ValuePtr> prev = {});

  // Activation functions
  ValuePtr relu();

  // automatic differentiation from this node backwards
  void backward();
};

// to write auto c = a * b + d;
ValuePtr operator+(const ValuePtr& lhs, const ValuePtr& rhs);
ValuePtr operator*(const ValuePtr& lhs, const ValuePtr& rhs);
