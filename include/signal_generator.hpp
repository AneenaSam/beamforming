#pragma once

#include "configuration.hpp"
#include "sensor_array.hpp"
#include <complex>
#include <cstdint>
#include <vector>

namespace sycluca {

using Complex = std::complex<float>;
using ComplexMatrix = std::vector<std::vector<Complex>>;

class SignalGenerator {
public:
    static ComplexMatrix generate(const SensorArray& array,
                                  const Configuration& config,
                                  std::uint64_t seed);
};

}
