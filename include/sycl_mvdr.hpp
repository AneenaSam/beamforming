#pragma once

#include "circular_array.hpp"
#include "steering_vector.hpp"
#include <vector>

namespace beamforming {

void computeMVDRSpectrumSYCL(
    const std::vector<Sensor>& sensors,
    const std::vector<std::vector<Complex>>& lower_factor,
    const std::vector<double>& scan_angles_deg,
    double wavenumber,
    std::vector<double>& powers);

} // namespace beamforming
