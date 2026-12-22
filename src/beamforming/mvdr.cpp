#include "beamforming.hpp"
#include <cmath>
#include <stdexcept>

namespace sycluca {

BeamformingResult Beamforming::mvdr(
    const SensorArray& array,
    const std::vector<std::vector<Complex>>& covariance_matrix) {
    const std::size_t M = array.sensors().size();
    if (covariance_matrix.size() != M) {
        throw std::invalid_argument("Covariance dimension mismatch");
    }

    std::vector<std::vector<Complex>> lower(M, std::vector<Complex>(M));
    for (std::size_t i = 0; i < M; ++i) {
        if (covariance_matrix[i].size() != M) {
            throw std::invalid_argument("Covariance matrix must be square");
        }
        for (std::size_t j = 0; j <= i; ++j) {
            Complex sum = covariance_matrix[i][j];
            if (i == j) {
                sum += Complex(1e-3f, 0.0f);
            }
            for (std::size_t k = 0; k < j; ++k) {
                sum -= lower[i][k] * std::conj(lower[j][k]);
            }
            if (i == j) {
                if (sum.real() <= 0.0f || std::abs(sum.imag()) > 1e-4f) {
                    throw std::runtime_error(
                        "Diagonally loaded covariance is not positive definite");
                }
                lower[i][j] = Complex(std::sqrt(sum.real()), 0.0f);
            } else {
                lower[i][j] = sum / lower[j][j].real();
            }
        }
    }

    BeamformingResult result;
    const Configuration& config = array.configuration();
    const double wavelength = config.speed_of_sound / config.signal_frequency;
    const double wavenumber = 2.0 * 3.14159265358979323846 / wavelength;
    const double elevation = config.source_elevation_deg
                           * 3.14159265358979323846 / 180.0;
    std::vector<Complex> intermediate(M);
    std::vector<Complex> solution(M);

    for (double angle = config.scan_start_deg; angle < config.scan_end_deg;
         angle += config.scan_step_deg) {
        result.angles.push_back(angle);
        const double azimuth = angle * 3.14159265358979323846 / 180.0;
        std::vector<Complex> steering(M);
        for (std::size_t sensor = 0; sensor < M; ++sensor) {
            const Sensor& position = array.sensors()[sensor];
            const double projection =
                position.x * std::cos(elevation) * std::cos(azimuth)
                + position.y * std::cos(elevation) * std::sin(azimuth)
                + position.z * std::sin(elevation);
            const double phase = wavenumber * projection;
            steering[sensor] = Complex(std::cos(phase), std::sin(phase));
        }

        for (std::size_t row = 0; row < M; ++row) {
            Complex residual = steering[row];
            for (std::size_t column = 0; column < row; ++column) {
                residual -= lower[row][column] * intermediate[column];
            }
            intermediate[row] = residual / lower[row][row].real();
        }
        for (std::size_t reverse = 0; reverse < M; ++reverse) {
            const std::size_t row = M - reverse - 1;
            Complex residual = intermediate[row];
            for (std::size_t column = row + 1; column < M; ++column) {
                residual -= std::conj(lower[column][row]) * solution[column];
            }
            solution[row] = residual / lower[row][row].real();
        }

        Complex denominator(0.0f, 0.0f);
        for (std::size_t i = 0; i < M; ++i) {
            denominator += std::conj(steering[i]) * solution[i];
        }
        const double value = denominator.real() > 0.0f
                           ? 1.0 / denominator.real()
                           : 0.0;
        result.power.push_back(value);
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
