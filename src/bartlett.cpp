#include "bartlett.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#ifdef BEAMFORMING_ENABLE_SYCL
#include "sycl_processing.hpp"
#endif

namespace beamforming {

BartlettBeamformer::BartlettBeamformer(const CircularArray& array)
    : array_(array), steering_calc_(array) {}

BeamformingResult BartlettBeamformer::scan(
    const CovarianceMatrix& cov, double start_deg, double end_deg, double step_deg) const {
    
    BeamformingResult result;
    const auto& Rxx = cov.getMatrix();
    const size_t M = Rxx.size();
    if (M == 0) return result;
    if (!std::isfinite(start_deg) || !std::isfinite(end_deg)
        || !std::isfinite(step_deg) || step_deg <= 0.0 || end_deg <= start_deg) {
        throw std::invalid_argument("Bartlett scan requires finite bounds and a positive step.");
    }
    for (const auto& row : Rxx) {
        if (row.size() != M) {
            throw std::invalid_argument("Bartlett requires a square covariance matrix.");
        }
    }

    std::vector<double> scan_angles;
#ifdef BEAMFORMING_ENABLE_SYCL
    for (double angle = start_deg; angle < end_deg; angle += step_deg) {
        scan_angles.push_back(angle);
    }
#else
    auto steering_grid = steering_calc_.computeGrid(start_deg, end_deg, step_deg, scan_angles);
#endif
    const size_t num_angles = scan_angles.size();

    result.angles_deg = scan_angles;
    result.power_linear.resize(num_angles);
    result.power_db.resize(num_angles);

#ifdef BEAMFORMING_ENABLE_SYCL
    std::vector<std::vector<double>> covariance_real(M, std::vector<double>(M));
    std::vector<std::vector<double>> covariance_imag(M, std::vector<double>(M));
    for (size_t row = 0; row < M; ++row) {
        for (size_t column = 0; column < M; ++column) {
            covariance_real[row][column] = Rxx[row][column].real();
            covariance_imag[row][column] = Rxx[row][column].imag();
        }
    }
    computeBartlettSpectrumSYCL(
        array_.getSensors(), covariance_real, covariance_imag, scan_angles,
        array_.getConfig().wavenumber(), result.power_linear);
#else
    const double inv_M2 = 1.0 / (static_cast<double>(M) * static_cast<double>(M));
    for (size_t a = 0; a < num_angles; ++a) {
        const auto& steer = steering_grid[a];

        // Compute v = Rxx * a(theta)
        // Then P(theta) = steer^H * v / M^2
        Complex p_complex(0.0, 0.0);
        for (size_t i = 0; i < M; ++i) {
            Complex v_i(0.0, 0.0);
            for (size_t j = 0; j < M; ++j) {
                v_i += Rxx[i][j] * steer[j];
            }
            // steer^H[i] * v_i = conj(steer[i]) * v_i
            p_complex += std::conj(steer[i]) * v_i;
        }

        double p = p_complex.real() * inv_M2;
        if (p < 0.0) p = 0.0; // Enforce non-negativity against numerical precision limits

        result.power_linear[a] = p;
    }
#endif

    if (scan_angles.empty()) {
        return result;
    }

    for (size_t angle = 0; angle < num_angles; ++angle) {
        if (!std::isfinite(result.power_linear[angle]) || result.power_linear[angle] < 0.0) {
            throw std::runtime_error("Bartlett produced an invalid spectrum value.");
        }
        if (result.power_linear[angle] > result.max_power_linear) {
            result.max_power_linear = result.power_linear[angle];
            result.peak_index = angle;
        }
    }
    result.estimated_doa_deg = scan_angles[result.peak_index];

    // Compute normalized power in decibels (max is 0 dB)
    const double eps = 1e-12;
    for (size_t a = 0; a < num_angles; ++a) {
        double ratio = (result.power_linear[a] + eps) / (result.max_power_linear + eps);
        result.power_db[a] = 10.0 * std::log10(ratio);
    }

    return result;
}

bool BartlettBeamformer::exportToCSV(
    const BeamformingResult& result, double true_doa_deg, const std::string& filepath) {
    
    std::ofstream file(filepath);
    if (!file.is_open()) return false;

    file << "# Bartlett Beamforming Spatial Spectrum\n";
    file << "# TrueDOADeg=" << true_doa_deg << "\n";
    file << "# EstimatedDOADeg=" << result.estimated_doa_deg << "\n";
    file << "# AngularErrorDeg=" << std::abs(result.estimated_doa_deg - true_doa_deg) << "\n";
    file << "# MaxPowerLinear=" << result.max_power_linear << "\n";
    file << "angle_deg,power_linear,power_db\n";

    for (size_t i = 0; i < result.angles_deg.size(); ++i) {
        file << std::fixed << std::setprecision(2) << result.angles_deg[i] << ","
             << std::scientific << std::setprecision(6) << result.power_linear[i] << ","
             << std::fixed << std::setprecision(4) << result.power_db[i] << "\n";
    }

    file.close();
    return true;
}

} // namespace beamforming

