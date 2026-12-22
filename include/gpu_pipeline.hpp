#pragma once

#include "beamforming.hpp"
#include "configuration.hpp"
#include "sensor_array.hpp"
#include "signal_generator.hpp"
#include <string>

namespace sycluca {

struct GpuPipelineResult {
    BeamformingResult bartlett;
    BeamformingResult mvdr;
    double covariance_kernel_ms = 0.0;
    double steering_kernel_ms = 0.0;
    double bartlett_kernel_ms = 0.0;
    double mvdr_kernel_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double pipeline_ms = 0.0;
    std::string status;
};

GpuPipelineResult runGpuPipeline(const SensorArray& array,
                                 const Configuration& config,
                                 const ComplexMatrix& observations);

}
