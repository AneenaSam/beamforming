#include "beamforming.hpp"
#include <stdexcept>

namespace sycluca {

std::vector<std::vector<Complex>> Beamforming::covariance(const ComplexMatrix& observations) {
    if (observations.empty() || observations.front().empty()) {
        throw std::invalid_argument("Cannot compute covariance from empty observations");
    }
    const std::size_t M = observations.size();
    const std::size_t N = observations.front().size();
    for (const auto& row : observations) {
        if (row.size() != N) {
            throw std::invalid_argument("Observation matrix is not rectangular");
        }
    }

    std::vector<std::vector<Complex>> result(M, std::vector<Complex>(M));
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = i; j < M; ++j) {
            Complex sum(0.0f, 0.0f);
            for (std::size_t snapshot = 0; snapshot < N; ++snapshot) {
                sum += observations[i][snapshot]
                     * std::conj(observations[j][snapshot]);
            }
            result[i][j] = sum / static_cast<float>(N);
            result[j][i] = std::conj(result[i][j]);
        }
    }
    return result;
}

}
