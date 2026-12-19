#include "mvdr.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#ifdef BEAMFORMING_ENABLE_SYCL
#include "sycl_mvdr.hpp"
#endif

namespace beamforming {
namespace {

std::vector<std::vector<Complex>> choleskyFactor(
    const std::vector<std::vector<Complex>>& matrix,
    double diagonal_loading) {
    const size_t dimension = matrix.size();
    std::vector<std::vector<Complex>> lower(
        dimension, std::vector<Complex>(dimension, Complex(0.0, 0.0)));

    for (size_t row = 0; row < dimension; ++row) {
        for (size_t column = 0; column <= row; ++column) {
            Complex value = matrix[row][column];
            if (row == column) {
                value += diagonal_loading;
            }
            for (size_t k = 0; k < column; ++k) {
                value -= lower[row][k] * std::conj(lower[column][k]);
            }

            if (row == column) {
                const double diagonal = value.real();
                if (!std::isfinite(diagonal) || diagonal <= 0.0
                    || std::abs(value.imag()) > std::max(
                        diagonal_loading * 1e-3,
                        std::numeric_limits<double>::epsilon() * std::max(1.0, diagonal) * 16.0)) {
                    throw std::runtime_error(
                        "MVDR covariance factorization failed; increase diagonal loading.");
                }
                lower[row][column] = Complex(std::sqrt(diagonal), 0.0);
            } else {
                lower[row][column] = value / lower[column][column].real();
            }
        }
    }

    return lower;
}

std::vector<Complex> solveLowerTriangular(
    const std::vector<std::vector<Complex>>& lower,
    const std::vector<Complex>& right_hand_side) {
    std::vector<Complex> solution(right_hand_side.size());
    for (size_t row = 0; row < lower.size(); ++row) {
        Complex value = right_hand_side[row];
        for (size_t column = 0; column < row; ++column) {
            value -= lower[row][column] * solution[column];
        }
        solution[row] = value / lower[row][row].real();
    }
    return solution;
}

void normalizeSpectrum(BeamformingResult& result) {
    const double epsilon = std::numeric_limits<double>::epsilon();
    for (size_t i = 0; i < result.power_linear.size(); ++i) {
        result.power_db[i] = 10.0 * std::log10(
            std::max(result.power_linear[i], epsilon) / result.max_power_linear);
    }
}

} // namespace

MVDRBeamformer::MVDRBeamformer(const CircularArray& array)
    : array_(array), steering_calc_(array) {}

BeamformingResult MVDRBeamformer::scan(const CovarianceMatrix& cov,
                                       double start_deg,
                                       double end_deg,
                                       double step_deg,
                                       double diagonal_loading) const {
    const auto& covariance = cov.getMatrix();
    const size_t dimension = covariance.size();
    if (dimension == 0) {
        return {};
    }
    if (diagonal_loading < 0.0 || !std::isfinite(diagonal_loading)) {
        throw std::invalid_argument("MVDR diagonal loading must be finite and non-negative.");
    }
    if (!std::isfinite(start_deg) || !std::isfinite(end_deg)
        || !std::isfinite(step_deg) || step_deg <= 0.0 || end_deg <= start_deg) {
        throw std::invalid_argument("MVDR scan requires finite bounds and a positive step.");
    }
    for (const auto& row : covariance) {
        if (row.size() != dimension) {
            throw std::invalid_argument("MVDR requires a square covariance matrix.");
        }
    }

    double mean_diagonal = 0.0;
    for (size_t i = 0; i < dimension; ++i) {
        mean_diagonal += covariance[i][i].real();
    }
    mean_diagonal /= static_cast<double>(dimension);
    const double loading = diagonal_loading * mean_diagonal;
    const auto lower = choleskyFactor(covariance, loading);

    std::vector<double> scan_angles;
#ifdef BEAMFORMING_ENABLE_SYCL
    for (double angle = start_deg; angle < end_deg; angle += step_deg) {
        scan_angles.push_back(angle);
    }
#else
    const auto steering_grid = steering_calc_.computeGrid(
        start_deg, end_deg, step_deg, scan_angles);
#endif
    BeamformingResult result;
    result.angles_deg = scan_angles;
    result.power_linear.resize(scan_angles.size());
    result.power_db.resize(scan_angles.size());

#ifdef BEAMFORMING_ENABLE_SYCL
    computeMVDRSpectrumSYCL(
        array_.getSensors(), lower, scan_angles, array_.getConfig().wavenumber(),
        result.power_linear);
#endif

    for (size_t angle = 0; angle < scan_angles.size(); ++angle) {
#ifdef BEAMFORMING_ENABLE_SYCL
        const double power = result.power_linear[angle];
        if (!std::isfinite(power) || power <= 0.0) {
            throw std::runtime_error("SYCL MVDR produced an invalid spectrum value.");
        }
#else
        const auto whitened_steering = solveLowerTriangular(lower, steering_grid[angle]);
        double denominator = 0.0;
        for (const auto& value : whitened_steering) {
            denominator += std::norm(value);
        }
        if (!std::isfinite(denominator) || denominator <= 0.0) {
            throw std::runtime_error("MVDR produced an invalid steering denominator.");
        }

        const double power = 1.0 / denominator;
        result.power_linear[angle] = power;
#endif
        if (power > result.max_power_linear) {
            result.max_power_linear = power;
            result.peak_index = angle;
        }
    }

    if (!scan_angles.empty()) {
        result.estimated_doa_deg = scan_angles[result.peak_index];
        normalizeSpectrum(result);
    }
    return result;
}

bool MVDRBeamformer::exportToCSV(const BeamformingResult& result,
                                 double true_doa_deg,
                                 const std::string& filepath) {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        return false;
    }

    file << "# MVDR Beamforming Spatial Spectrum\n";
    file << "# TrueDOADeg=" << true_doa_deg << "\n";
    file << "# EstimatedDOADeg=" << result.estimated_doa_deg << "\n";
    file << "# MaxPowerLinear=" << result.max_power_linear << "\n";
    file << "angle_deg,power_linear,power_db\n";
    for (size_t i = 0; i < result.angles_deg.size(); ++i) {
        file << std::fixed << std::setprecision(2) << result.angles_deg[i] << ","
             << std::scientific << std::setprecision(6) << result.power_linear[i] << ","
             << std::fixed << std::setprecision(4) << result.power_db[i] << "\n";
    }
    return static_cast<bool>(file);
}

} // namespace beamforming
