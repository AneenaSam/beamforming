#include "sensor_array.hpp"
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace sycluca {

SensorArray::SensorArray(const Configuration& configuration)
    : configuration_(configuration) {
    std::string error;
    if (!configuration_.validate(error)) {
        throw std::invalid_argument(error);
    }

    for (std::size_t ring = 0; ring < configuration_.ring_count; ++ring) {
        const double z = (static_cast<double>(ring)
                          - 0.5 * (static_cast<double>(configuration_.ring_count) - 1.0))
                          * configuration_.ring_spacing;
        for (std::size_t sensor = 0; sensor < configuration_.sensors_per_ring; ++sensor) {
            const double theta = 2.0 * 3.14159265358979323846
                               * static_cast<double>(sensor)
                               / static_cast<double>(configuration_.sensors_per_ring);
            sensors_.push_back({
                sensors_.size(), ring,
                configuration_.radius * std::cos(theta),
                configuration_.radius * std::sin(theta),
                z
            });
        }
    }
}

bool SensorArray::validate() const {
    if (sensors_.size() != configuration_.totalSensors()) {
        return false;
    }
    for (std::size_t i = 0; i < sensors_.size(); ++i) {
        if (sensors_[i].id != i) {
            return false;
        }
        const double radius = std::sqrt(sensors_[i].x * sensors_[i].x
                                      + sensors_[i].y * sensors_[i].y);
        if (std::abs(radius - configuration_.radius) > 1e-6) {
            return false;
        }
    }
    return true;
}

bool SensorArray::exportCsv(const std::string& path) const {
    std::ofstream output(path);
    if (!output) {
        return false;
    }
    output << "# NumSensors=" << sensors_.size() << "\n";
    output << "# NumRings=" << configuration_.ring_count << "\n";
    output << "# SensorsPerRing=" << configuration_.sensors_per_ring << "\n";
    output << "# RingSpacingM=" << configuration_.ring_spacing << "\n";
    output << "sensor_id,ring_id,x_m,y_m,z_m\n";
    output << std::fixed << std::setprecision(8);
    for (const Sensor& sensor : sensors_) {
        output << sensor.id << ',' << sensor.ring << ','
               << sensor.x << ',' << sensor.y << ',' << sensor.z << '\n';
    }
    return output.good();
}

}
