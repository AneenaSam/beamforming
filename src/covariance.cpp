#include "covariance.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <stdexcept>
#ifdef BEAMFORMING_ENABLE_SYCL
#include "sycl_processing.hpp"
#endif

namespace beamforming {

void CovarianceMatrix::compute(const std::vector<std::vector<Complex>>& X) {
    if (X.empty() || X[0].empty()) return;

    const size_t M = X.size();
    const size_t N = X[0].size();
#ifdef BEAMFORMING_ENABLE_SYCL
    std::vector<std::vector<double>> snapshots_real(M, std::vector<double>(N));
    std::vector<std::vector<double>> snapshots_imag(M, std::vector<double>(N));
    for (size_t sensor = 0; sensor < M; ++sensor) {
        if (X[sensor].size() != N) {
            throw std::invalid_argument("Covariance snapshots must have equal lengths.");
        }
        for (size_t snapshot = 0; snapshot < N; ++snapshot) {
            snapshots_real[sensor][snapshot] = X[sensor][snapshot].real();
            snapshots_imag[sensor][snapshot] = X[sensor][snapshot].imag();
        }
    }
    std::vector<std::vector<double>> covariance_real;
    std::vector<std::vector<double>> covariance_imag;
    computeCovarianceSYCL(
        snapshots_real, snapshots_imag, covariance_real, covariance_imag);
    Rxx_.assign(M, std::vector<Complex>(M));
    for (size_t row = 0; row < M; ++row) {
        for (size_t column = 0; column < M; ++column) {
            Rxx_[row][column] =
                Complex(covariance_real[row][column], covariance_imag[row][column]);
        }
    }
    return;
#else
    const double inv_N = 1.0 / static_cast<double>(N);

    Rxx_.assign(M, std::vector<Complex>(M, Complex(0.0, 0.0)));

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = i; j < M; ++j) {
            Complex sum(0.0, 0.0);
            for (size_t n = 0; n < N; ++n) {
                // X[i][n] * conj(X[j][n])
                sum += X[i][n] * std::conj(X[j][n]);
            }
            Complex val = sum * inv_N;
            Rxx_[i][j] = val;
            if (i != j) {
                Rxx_[j][i] = std::conj(val); // Exploit Hermitian symmetry
            }
        }
    }
#endif
}

bool CovarianceMatrix::verifyHermitian(double tolerance) const {
    const size_t M = Rxx_.size();
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < M; ++j) {
            Complex diff = Rxx_[i][j] - std::conj(Rxx_[j][i]);
            if (std::abs(diff) > tolerance) {
                return false;
            }
        }
    }
    return true;
}

bool CovarianceMatrix::verifyPositiveDiagonal() const {
    const size_t M = Rxx_.size();
    for (size_t i = 0; i < M; ++i) {
        if (Rxx_[i][i].real() < 0.0 || std::abs(Rxx_[i][i].imag()) > 1e-6) {
            return false;
        }
    }
    return true;
}

bool CovarianceMatrix::exportToCSV(const std::string& real_path, const std::string& imag_path) const {
    std::ofstream f_real(real_path);
    std::ofstream f_imag(imag_path);
    if (!f_real.is_open() || !f_imag.is_open()) return false;

    const size_t M = Rxx_.size();
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < M; ++j) {
            f_real << std::fixed << std::setprecision(6) << Rxx_[i][j].real();
            f_imag << std::fixed << std::setprecision(6) << Rxx_[i][j].imag();
            if (j + 1 < M) {
                f_real << ",";
                f_imag << ",";
            }
        }
        f_real << "\n";
        f_imag << "\n";
    }
    return true;
}

} // namespace beamforming

