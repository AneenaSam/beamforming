#pragma once

#include "beamforming_result.hpp"
#include "covariance.hpp"
#include "steering_vector.hpp"
#include <string>

namespace beamforming {

class MVDRBeamformer {
public:
    explicit MVDRBeamformer(const CircularArray& array);

    BeamformingResult scan(const CovarianceMatrix& cov,
                           double start_deg = 0.0,
                           double end_deg = 360.0,
                           double step_deg = 1.0,
                           double diagonal_loading = 1e-6) const;

    static bool exportToCSV(const BeamformingResult& result,
                            double true_doa_deg,
                            const std::string& filepath);

private:
    CircularArray array_;
    SteeringVectorCalculator steering_calc_;
};

} // namespace beamforming
