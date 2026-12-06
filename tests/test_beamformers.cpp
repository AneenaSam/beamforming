#include "bartlett.hpp"
#include "mvdr.hpp"
#include <cmath>
#include <iostream>
#include <vector>

int main() {
    beamforming::ArrayConfig config;
    config.num_sensors = 36;
    beamforming::CircularArray array(config);

    constexpr double true_doa_deg = 73.0;
    beamforming::SteeringVectorCalculator steering_calculator(array);
    const auto steering = steering_calculator.compute(true_doa_deg);
    const size_t sensor_count = array.getSensorCount();
    std::vector<std::vector<beamforming::Complex>> snapshots(
        sensor_count, std::vector<beamforming::Complex>(sensor_count + 1));

    for (size_t sensor = 0; sensor < sensor_count; ++sensor) {
        snapshots[sensor][0] = 4.0 * steering[sensor];
        snapshots[sensor][sensor + 1] = beamforming::Complex(1.0, 0.0);
    }

    beamforming::CovarianceMatrix covariance;
    covariance.compute(snapshots);

    beamforming::BartlettBeamformer bartlett(array);
    const auto bartlett_result = bartlett.scan(covariance);
    if (std::abs(bartlett_result.estimated_doa_deg - true_doa_deg) > 1.0) {
        std::cerr << "Bartlett peak did not identify the known source direction.\n";
        return 1;
    }

    beamforming::MVDRBeamformer mvdr(array);
    const auto mvdr_result = mvdr.scan(covariance);
    if (std::abs(mvdr_result.estimated_doa_deg - true_doa_deg) > 1.0) {
        std::cerr << "MVDR peak did not identify the known source direction.\n";
        return 1;
    }
    if (mvdr_result.angles_deg.size() != 360 || mvdr_result.power_db.size() != 360
        || !std::isfinite(mvdr_result.max_power_linear)
        || mvdr_result.max_power_linear <= 0.0) {
        std::cerr << "MVDR returned an invalid spatial spectrum.\n";
        return 1;
    }

    std::vector<std::vector<beamforming::Complex>> rank_deficient_snapshots(
        sensor_count, std::vector<beamforming::Complex>(4));
    for (size_t sensor = 0; sensor < sensor_count; ++sensor) {
        for (size_t snapshot = 0; snapshot < 4; ++snapshot) {
            rank_deficient_snapshots[sensor][snapshot] =
                steering[sensor] * static_cast<double>(snapshot + 1);
        }
    }
    beamforming::CovarianceMatrix rank_deficient_covariance;
    rank_deficient_covariance.compute(rank_deficient_snapshots);
    const auto loaded_mvdr_result = mvdr.scan(rank_deficient_covariance);
    if (std::abs(loaded_mvdr_result.estimated_doa_deg - true_doa_deg) > 1.0) {
        std::cerr << "Diagonally loaded MVDR failed on a rank-deficient covariance matrix.\n";
        return 1;
    }

    std::cout << "Bartlett and MVDR identified the source at "
              << mvdr_result.estimated_doa_deg << " degrees.\n";
    return 0;
}
