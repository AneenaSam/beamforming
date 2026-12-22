#include "cpu_pipeline.hpp"

namespace sycluca {

CpuPipelineResult runCpuPipeline(const SensorArray& array,
                                 const Configuration& config,
                                 std::uint64_t seed) {
    CpuPipelineResult result;
    result.observations = SignalGenerator::generate(array, config, seed);
    result.covariance_matrix = Beamforming::covariance(result.observations);
    result.bartlett = Beamforming::bartlett(array, result.covariance_matrix);
    result.mvdr = Beamforming::mvdr(array, result.covariance_matrix);
    result.music = Beamforming::music(array, result.covariance_matrix, 1);
    return result;
}

}
