// testing if all files work correctly together
#include <iostream>
#include "Middleend/Test/middleend.h"

int main() {
  std::cout << "main\n";
  compiler::testClass test;
  test.what();
}