#pragma once

#include "beamforming.hpp"
#include "configuration.hpp"
#include "sensor_array.hpp"
#include "signal_generator.hpp"

namespace sycluca {

struct CpuPipelineResult {
    ComplexMatrix observations;
    std::vector<std::vector<Complex>> covariance_matrix;
    BeamformingResult bartlett;
    BeamformingResult mvdr;
    BeamformingResult music;
};

CpuPipelineResult runCpuPipeline(const SensorArray& array,
                                 const Configuration& config,
                                 std::uint64_t seed);

}
