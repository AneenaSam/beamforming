#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace sycluca {

struct Configuration {
    std::size_t ring_count = 7;
    std::size_t sensors_per_ring = 72;
    double radius = 0.5145;
    double ring_spacing = 0.1;
    double speed_of_sound = 343.0;
    double signal_frequency = 1000.0;
    double sampling_frequency = 8000.0;
    std::size_t snapshot_count = 512;
    double snr_db = 20.0;
    double source_azimuth_deg = 45.0;
    double source_elevation_deg = 0.0;
    double scan_start_deg = 0.0;
    double scan_end_deg = 360.0;
    double scan_step_deg = 1.0;

    std::size_t totalSensors() const { return ring_count * sensors_per_ring; }
    static std::vector<std::size_t> supportedSensorCounts();
    bool validate(std::string& error) const;
};

}
