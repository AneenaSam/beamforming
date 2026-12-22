#include "configuration.hpp"
#include <sstream>

namespace sycluca {

std::vector<std::size_t> Configuration::supportedSensorCounts() {
    return {72, 144, 288, 576, 1152, 2304, 4608};
}

bool Configuration::validate(std::string& error) const {
    if (ring_count == 0) {
        error = "ring_count must be greater than zero";
        return false;
    }
    if (sensors_per_ring == 0) {
        error = "sensors_per_ring must be greater than zero";
        return false;
    }
    if (ring_count * sensors_per_ring > 32256) {
        error = "total sensor count exceeds the configured maximum";
        return false;
    }
    if (ring_spacing < 0.0 || radius <= 0.0) {
        error = "radius and ring_spacing must be valid";
        return false;
    }
    if (signal_frequency <= 0.0 || sampling_frequency <= 0.0
        || snapshot_count == 0 || speed_of_sound <= 0.0) {
        error = "signal and sampling parameters must be positive";
        return false;
    }
    if (scan_end_deg <= scan_start_deg || scan_step_deg <= 0.0) {
        error = "angular scan parameters are invalid";
        return false;
    }
    return true;
}

}
