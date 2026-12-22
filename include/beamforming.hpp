#pragma once

#include "configuration.hpp"
#include "sensor_array.hpp"
#include "signal_generator.hpp"
#include <string>
#include <vector>

namespace sycluca {

using ComplexSpectrum = std::vector<std::complex<double>>;

struct BeamformingResult {
    std::vector<double> angles;
    std::vector<double> power;
    double estimated_azimuth = 0.0;
};

class Beamforming {
public:
    static std::vector<std::vector<Complex>> covariance(const ComplexMatrix& observations);
    static BeamformingResult bartlett(const SensorArray& array,
                                      const std::vector<std::vector<Complex>>& covariance);
    static BeamformingResult mvdr(const SensorArray& array,
                                  const std::vector<std::vector<Complex>>& covariance);
    static BeamformingResult music(const SensorArray& array,
                                   const std::vector<std::vector<Complex>>& covariance,
                                   std::size_t signal_sources = 1);
};

}
