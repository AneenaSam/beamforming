#include "sensor_array.hpp"
#include <cmath>
#include <iostream>

int main() {
    sycluca::Configuration config;
    sycluca::SensorArray array(config);
    if (!array.validate()) return 1;
    if (array.sensors().size() != 504) return 2;
    if (array.configuration().ring_count != 7) return 3;

    for (std::size_t sensors_per_ring : {72u, 144u, 288u, 576u, 1152u, 2304u, 4608u}) {
        config.sensors_per_ring = sensors_per_ring;
        sycluca::SensorArray scaled(config);
        if (!scaled.validate()) return 4;
        if (scaled.sensors().size() != 7 * sensors_per_ring) return 5;
    }

    std::cout << "Geometry tests passed\n";
    return 0;
}
