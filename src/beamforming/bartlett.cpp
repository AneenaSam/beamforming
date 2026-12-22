#include "beamforming.hpp"
#include <cmath>
#include <stdexcept>

namespace sycluca {

BeamformingResult Beamforming::bartlett(
    const SensorArray& array,
    const std::vector<std::vector<Complex>>& covariance_matrix) {
    const std::size_t M = array.sensors().size();
    if (covariance_matrix.size() != M) {
        throw std::invalid_argument("Covariance dimension mismatch");
    }

    BeamformingResult result;
    const Configuration& config = array.configuration();
    const double wavelength = config.speed_of_sound / config.signal_frequency;
    const double k = 2.0 * 3.14159265358979323846 / wavelength;
    for (double angle = config.scan_start_deg; angle < config.scan_end_deg;
         angle += config.scan_step_deg) {
        result.angles.push_back(angle);
        const double azimuth = angle * 3.14159265358979323846 / 180.0;
        const double elevation = config.source_elevation_deg
                               * 3.14159265358979323846 / 180.0;
        std::vector<Complex> steering(M);
        for (std::size_t sensor = 0; sensor < M; ++sensor) {
            const Sensor& position = array.sensors()[sensor];
            const double projection = position.x * std::cos(elevation) * std::cos(azimuth)
                                    + position.y * std::cos(elevation) * std::sin(azimuth)
                                    + position.z * std::sin(elevation);
            const double phase = k * projection;
            steering[sensor] = Complex(std::cos(phase), std::sin(phase));
        }

        std::vector<Complex> product(M);
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < M; ++j) {
                product[i] += covariance_matrix[i][j] * steering[j];
            }
        }
        Complex power(0.0f, 0.0f);
        for (std::size_t i = 0; i < M; ++i) {
            power += std::conj(steering[i]) * product[i];
        }
        result.power.push_back(power.real() / static_cast<double>(M * M));
    }

    if (!result.power.empty()) {
        std::size_t peak = 0;
        for (std::size_t i = 1; i < result.power.size(); ++i) {
            if (result.power[i] > result.power[peak]) {
                peak = i;
            }
        }
        result.estimated_azimuth = result.angles[peak];
    }
    return result;
}

}
