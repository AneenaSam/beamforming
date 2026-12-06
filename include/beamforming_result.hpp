#pragma once

#include <cstddef>
#include <vector>

namespace beamforming {

struct BeamformingResult {
    std::vector<double> angles_deg;
    std::vector<double> power_linear;
    std::vector<double> power_db;
    double max_power_linear = 0.0;
    double estimated_doa_deg = 0.0;
    size_t peak_index = 0;
};

} // namespace beamforming
