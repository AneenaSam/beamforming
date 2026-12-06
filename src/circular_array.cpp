#include "circular_array.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <stdexcept>

namespace beamforming {

CircularArray::CircularArray(const ArrayConfig& config)
    : config_(config) {
    generateSensors();
}

void CircularArray::generateSensors() {
    if (config_.num_rings == 0 || config_.num_sensors < 3
        || config_.num_rings > config_.num_sensors / 3) {
        throw std::invalid_argument("A circular array requires at least three sensors per ring.");
    }

    sensors_.clear();
    sensors_.reserve(config_.num_sensors);

    const double max_radius = config_.radius();
    size_t sensor_id = 0;

    for (size_t ring = 0; ring < config_.num_rings; ++ring) {
        const size_t ring_sensor_count = config_.sensors_in_ring(ring);
        const double ring_radius = max_radius * static_cast<double>(ring + 1)
            / static_cast<double>(config_.num_rings);
        const double d_theta = (2.0 * M_PI) / static_cast<double>(ring_sensor_count);
        const double angular_offset = (ring % 2 == 0) ? 0.0 : 0.5;

        for (size_t sensor = 0; sensor < ring_sensor_count; ++sensor) {
            const double theta_m = (static_cast<double>(sensor) + angular_offset) * d_theta;
            const double theta_deg = theta_m * (180.0 / M_PI);
            double x_m = ring_radius * std::cos(theta_m);
            double y_m = ring_radius * std::sin(theta_m);

            if (std::abs(x_m) < 1e-12) x_m = 0.0;
            if (std::abs(y_m) < 1e-12) y_m = 0.0;

            sensors_.push_back(Sensor{
                sensor_id++, ring, ring_radius, theta_m, theta_deg, x_m, y_m
            });
        }
    }
}

void CircularArray::setConfig(const ArrayConfig& config) {
    config_ = config;
    generateSensors();
}

double CircularArray::getInterElementArcDistance() const {
    return config_.radius() * config_.angular_spacing_rad();
}

bool CircularArray::exportToCSV(const std::string& filepath) const {
    std::ofstream file(filepath);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file for writing: " << filepath << std::endl;
        return false;
    }

    // Write metadata header comments
    file << "# Circular Array Sensor Positions\n";
    file << "# NumSensors=" << config_.num_sensors << "\n";
    file << "# NumRings=" << config_.num_rings << "\n";
    file << "# FrequencyHz=" << config_.signal_frequency << "\n";
    file << "# SpeedOfSoundMps=" << config_.speed_of_sound << "\n";
    file << "# WavelengthM=" << std::setprecision(6) << config_.wavelength() << "\n";
    file << "# RadiusM=" << std::setprecision(6) << config_.radius() << "\n";
    file << "# RadiusFactorLambda=" << config_.radius_wavelength_factor << "\n";
    file << "# InterElementArcDistM=" << std::setprecision(6) << getInterElementArcDistance() << "\n";

    // Write column headers
    file << "sensor_id,ring_id,radius_m,angle_rad,angle_deg,x_m,y_m\n";

    // Write sensor records
    for (const auto& s : sensors_) {
        file << s.id << ","
             << s.ring_id << ","
             << std::fixed << std::setprecision(8) << s.radius_m << ","
             << std::fixed << std::setprecision(8) << s.angle_rad << ","
             << std::setprecision(4) << s.angle_deg << ","
             << std::setprecision(8) << s.x << ","
             << std::setprecision(8) << s.y << "\n";
    }

    file.close();
    return true;
}

void CircularArray::printSummary(std::ostream& os) const {
    os << "========================================================\n";
    os << "       CIRCULAR SENSOR ARRAY GEOMETRY CONFIGURATION     \n";
    os << "========================================================\n";
    os << std::fixed << std::setprecision(4);
    os << "  Number of Sensors (M)     : " << config_.num_sensors << "\n";
    os << "  Number of Rings           : " << config_.num_rings << "\n";
    os << "  Signal Frequency (f)      : " << config_.signal_frequency << " Hz\n";
    os << "  Propagation Speed (c)     : " << config_.speed_of_sound << " m/s\n";
    os << "  Acoustic Wavelength (λ)   : " << config_.wavelength() << " m (" 
       << config_.wavelength() * 100.0 << " cm)\n";
    os << "  Array Radius (R)          : " << config_.radius() << " m (" 
       << config_.radius_wavelength_factor << " λ)\n";
    os << "  Angular Separation (Δθ)   : " << config_.angular_spacing_deg() << " deg ("
       << config_.angular_spacing_rad() << " rad)\n";
    os << "  Inter-element Arc Distance: " << getInterElementArcDistance() << " m ("
       << getInterElementArcDistance() / config_.wavelength() << " λ)\n";
    os << "--------------------------------------------------------\n";
    os << " ID | Ring | Radius (m) | Angle (deg) | Angle (rad) |   X (m)   |   Y (m)   \n";
    os << "----+------+------------+-------------+-------------+-----------+-----------\n";

    for (const auto& s : sensors_) {
        os << " " << std::setw(3) << s.id << " | "
           << std::setw(4) << (s.ring_id + 1) << " | "
           << std::setw(10) << std::setprecision(5) << s.radius_m << " | "
           << std::setw(11) << std::setprecision(2) << s.angle_deg << " | "
           << std::setw(11) << std::setprecision(4) << s.angle_rad << " | "
           << std::setw(9) << std::setprecision(5) << s.x << " | "
           << std::setw(9) << std::setprecision(5) << s.y << "\n";
    }
    os << "========================================================\n";
}

bool CircularArray::verifySensorCount() const {
    return sensors_.size() == config_.num_sensors;
}

bool CircularArray::verifyRadialDistance(double tolerance) const {
    for (const auto& s : sensors_) {
        double dist = std::sqrt(s.x * s.x + s.y * s.y);
        if (std::abs(dist - s.radius_m) > tolerance) {
            return false;
        }
    }
    return true;
}

bool CircularArray::verifyAngularSeparation(double tolerance) const {
    size_t first = 0;
    for (size_t ring = 0; ring < config_.num_rings; ++ring) {
        const size_t count = config_.sensors_in_ring(ring);
        const double expected_d_theta = (2.0 * M_PI) / static_cast<double>(count);

        for (size_t i = 0; i < count; ++i) {
            const size_t current_index = first + i;
            const size_t next_index = first + ((i + 1) % count);
            double diff = sensors_[next_index].angle_rad - sensors_[current_index].angle_rad;
            if (i + 1 == count) {
                diff += 2.0 * M_PI;
            }
            if (std::abs(diff - expected_d_theta) > tolerance) {
                return false;
            }
        }
        first += count;
    }
    return true;
}

} // namespace beamforming

