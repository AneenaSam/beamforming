#include "beamforming.hpp"
#include <cmath>

namespace sycluca {

BeamformingResult Beamforming::music(
    const SensorArray& array,
    const std::vector<std::vector<Complex>>& covariance_matrix,
    std::size_t signal_sources) {
    (void)signal_sources;
    const std::size_t M = array.sensors().size();
    std::vector<Complex> signal_vector(M, Complex(1.0f, 0.0f));
    for (std::size_t iteration = 0; iteration < 50; ++iteration) {
        std::vector<Complex> next(M, Complex(0.0f, 0.0f));
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < M; ++j) {
                next[i] += covariance_matrix[i][j] * signal_vector[j];
            }
        }
        double norm = 0.0;
        for (const Complex& value : next) {
            norm += std::norm(value);
        }
        norm = std::sqrt(norm);
        if (norm < 1e-12) {
            break;
        }
        for (std::size_t i = 0; i < M; ++i) {
            signal_vector[i] = next[i] / static_cast<float>(norm);
        }
    }

    BeamformingResult result;
    const Configuration& config = array.configuration();
    const double wavelength = config.speed_of_sound / config.signal_frequency;
    const double k = 2.0 * 3.14159265358979323846 / wavelength;
    const double elevation = config.source_elevation_deg
                           * 3.14159265358979323846 / 180.0;

    for (double angle = config.scan_start_deg; angle < config.scan_end_deg;
         angle += config.scan_step_deg) {
        result.angles.push_back(angle);
        const double azimuth = angle * 3.14159265358979323846 / 180.0;
        std::vector<Complex> steering(M);
        for (std::size_t sensor = 0; sensor < M; ++sensor) {
            const Sensor& position = array.sensors()[sensor];
            const double projection = position.x * std::cos(elevation) * std::cos(azimuth)
                                    + position.y * std::cos(elevation) * std::sin(azimuth)
                                    + position.z * std::sin(elevation);
            const double phase = k * projection;
            steering[sensor] = Complex(std::cos(phase), std::sin(phase));
        }

        Complex projection(0.0f, 0.0f);
        for (std::size_t i = 0; i < M; ++i) {
            projection += std::conj(signal_vector[i]) * steering[i];
        }
        double denominator = 1e-12;
        for (std::size_t i = 0; i < M; ++i) {
            const Complex noise_component =
                steering[i] - signal_vector[i] * projection;
            denominator += std::norm(noise_component);
        }
        result.power.push_back(1.0 / denominator);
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
