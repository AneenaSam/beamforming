#include "beamforming.hpp"
#include "cpu_pipeline.hpp"
#include "sensor_array.hpp"
#include "signal_generator.hpp"
#include <cmath>
#include <iostream>

int main() {
    sycluca::Configuration config;
    config.sensors_per_ring = 72;
    config.snapshot_count = 128;
    sycluca::SensorArray array(config);
    const auto observations =
        sycluca::SignalGenerator::generate(array, config, 12345);
    const auto covariance =
        sycluca::Beamforming::covariance(observations);
    const auto bartlett =
        sycluca::Beamforming::bartlett(array, covariance);
    if (!std::isfinite(bartlett.estimated_azimuth)) return 1;
    if (bartlett.power.empty()) return 2;

    const double error = std::abs(
        bartlett.estimated_azimuth - config.source_azimuth_deg);
    if (error > 5.0) return 3;
    const auto mvdr =
        sycluca::Beamforming::mvdr(array, covariance);
    if (!std::isfinite(mvdr.estimated_azimuth)) return 4;
    if (mvdr.power.empty()) return 5;
    std::cout << "Beamformer test passed, estimated "
              << bartlett.estimated_azimuth << " degrees\n";
    return 0;
}
