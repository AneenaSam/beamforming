#pragma once

#include "configuration.hpp"
#include <vector>
#include <string>

namespace sycluca {

struct Sensor {
    std::size_t id = 0;
    std::size_t ring = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

class SensorArray {
public:
    explicit SensorArray(const Configuration& configuration);
    const std::vector<Sensor>& sensors() const { return sensors_; }
    const Configuration& configuration() const { return configuration_; }
    bool validate() const;
    bool exportCsv(const std::string& path) const;

private:
    Configuration configuration_;
    std::vector<Sensor> sensors_;
};

}
