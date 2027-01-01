#include "spin.hpp"
int main(int argc, char **argv) {
  try {
    const int a = argc >= 2 ? std::stoi(argv[1]) : 4;
    const int end = argc >= 3 ? std::stoi(argv[2]) : 14;
    for (int n = a; n <= end; ++n) {
      Scale scale(n);
      for (int m = 0; m <= n; ++m)
        check_floor(scale, SpinBlock(n, m));
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
