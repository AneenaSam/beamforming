#include "sycl_delay.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <stdexcept>

namespace beamforming {

void computeSensorProjectionsSYCL(const std::vector<Sensor>& sensors,
                                 double source_angle_deg,
                                 double speed_of_sound,
                                 std::vector<double>& projections,
                                 std::vector<double>& time_delays) {
    const size_t count = sensors.size();
    if (projections.size() != count || time_delays.size() != count) {
        throw std::invalid_argument("SYCL delay output buffers must match the sensor count.");
    }

    std::vector<double> x(count);
    std::vector<double> y(count);
    for (size_t i = 0; i < count; ++i) {
        x[i] = sensors[i].x;
        y[i] = sensors[i].y;
    }

    const double theta = source_angle_deg * (3.14159265358979323846 / 180.0);
    const double ux = std::cos(theta);
    const double uy = std::sin(theta);
    sycl::queue queue;
    {
        sycl::buffer<double, 1> x_buffer(x.data(), sycl::range<1>(count));
        sycl::buffer<double, 1> y_buffer(y.data(), sycl::range<1>(count));
        sycl::buffer<double, 1> projection_buffer(projections.data(), sycl::range<1>(count));
        sycl::buffer<double, 1> delay_buffer(time_delays.data(), sycl::range<1>(count));

        queue.submit([&](sycl::handler& handler) {
            const auto x_values = x_buffer.get_access<sycl::access::mode::read>(handler);
            const auto y_values = y_buffer.get_access<sycl::access::mode::read>(handler);
            const auto projection_values = projection_buffer.get_access<sycl::access::mode::write>(handler);
            const auto delay_values = delay_buffer.get_access<sycl::access::mode::write>(handler);

            handler.parallel_for(sycl::range<1>(count), [=](sycl::id<1> index) {
                const size_t sensor = index[0];
                const double projection = x_values[sensor] * ux + y_values[sensor] * uy;
                projection_values[sensor] = projection;
                delay_values[sensor] = -projection / speed_of_sound;
            });
        });
        queue.wait_and_throw();
    }
}

} // namespace beamforming
