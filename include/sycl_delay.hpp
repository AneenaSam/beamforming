#pragma once

#include "circular_array.hpp"
#include <vector>

namespace beamforming {

void computeSensorProjectionsSYCL(const std::vector<Sensor>& sensors,
                                 double source_angle_deg,
                                 double speed_of_sound,
                                 std::vector<double>& projections,
                                 std::vector<double>& time_delays);

} // namespace beamforming
