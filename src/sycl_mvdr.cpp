#include "sycl_mvdr.hpp"
#include <sycl/sycl.hpp>
#include <stdexcept>

namespace beamforming {

void computeMVDRSpectrumSYCL(
    const std::vector<Sensor>& sensors,
    const std::vector<std::vector<Complex>>& lower_factor,
    const std::vector<double>& scan_angles_deg,
    double wavenumber,
    std::vector<double>& powers) {
    const size_t dimension = sensors.size();
    const size_t angle_count = scan_angles_deg.size();
    if (dimension == 0 || lower_factor.size() != dimension
        || powers.size() != angle_count) {
        throw std::invalid_argument("SYCL MVDR inputs have inconsistent dimensions.");
    }

    std::vector<double> x(dimension);
    std::vector<double> y(dimension);
    std::vector<double> lower_real(dimension * dimension);
    std::vector<double> lower_imag(dimension * dimension);
    for (size_t row = 0; row < dimension; ++row) {
        if (lower_factor[row].size() != dimension) {
            throw std::invalid_argument("SYCL MVDR requires a square Cholesky factor.");
        }
        x[row] = sensors[row].x;
        y[row] = sensors[row].y;
        for (size_t column = 0; column < dimension; ++column) {
            const size_t index = row * dimension + column;
            lower_real[index] = lower_factor[row][column].real();
            lower_imag[index] = lower_factor[row][column].imag();
        }
    }

    sycl::queue queue;
    {
        sycl::buffer<double, 1> x_buffer(x.data(), sycl::range<1>(dimension));
        sycl::buffer<double, 1> y_buffer(y.data(), sycl::range<1>(dimension));
        sycl::buffer<double, 1> lower_real_buffer(
            lower_real.data(), sycl::range<1>(dimension * dimension));
        sycl::buffer<double, 1> lower_imag_buffer(
            lower_imag.data(), sycl::range<1>(dimension * dimension));
        sycl::buffer<double, 1> angles_buffer(
            scan_angles_deg.data(), sycl::range<1>(angle_count));
        sycl::buffer<double, 1> powers_buffer(
            powers.data(), sycl::range<1>(angle_count));
        sycl::buffer<double, 1> solution_real_buffer(
            sycl::range<1>(angle_count * dimension));
        sycl::buffer<double, 1> solution_imag_buffer(
            sycl::range<1>(angle_count * dimension));

        queue.submit([&](sycl::handler& handler) {
            const auto x_values = x_buffer.get_access<sycl::access::mode::read>(handler);
            const auto y_values = y_buffer.get_access<sycl::access::mode::read>(handler);
            const auto lower_real_values =
                lower_real_buffer.get_access<sycl::access::mode::read>(handler);
            const auto lower_imag_values =
                lower_imag_buffer.get_access<sycl::access::mode::read>(handler);
            const auto angles = angles_buffer.get_access<sycl::access::mode::read>(handler);
            const auto spectrum =
                powers_buffer.get_access<sycl::access::mode::write>(handler);
            const auto solution_real =
                solution_real_buffer.get_access<sycl::access::mode::read_write>(handler);
            const auto solution_imag =
                solution_imag_buffer.get_access<sycl::access::mode::read_write>(handler);

            handler.parallel_for(sycl::range<1>(angle_count), [=](sycl::id<1> id) {
                const size_t angle_index = id[0];
                const double theta = angles[angle_index]
                    * (3.14159265358979323846 / 180.0);
                const double ux = sycl::cos(theta);
                const double uy = sycl::sin(theta);
                const size_t workspace_offset = angle_index * dimension;

                for (size_t row = 0; row < dimension; ++row) {
                    const double projection = x_values[row] * ux + y_values[row] * uy;
                    const double phase = -wavenumber * projection;
                    double residual_real = sycl::cos(phase);
                    double residual_imag = sycl::sin(phase);

                    for (size_t column = 0; column < row; ++column) {
                        const size_t factor_index = row * dimension + column;
                        const double factor_real = lower_real_values[factor_index];
                        const double factor_imag = lower_imag_values[factor_index];
                        const double value_real = solution_real[workspace_offset + column];
                        const double value_imag = solution_imag[workspace_offset + column];
                        residual_real -= factor_real * value_real - factor_imag * value_imag;
                        residual_imag -= factor_real * value_imag + factor_imag * value_real;
                    }

                    const double diagonal = lower_real_values[row * dimension + row];
                    solution_real[workspace_offset + row] = residual_real / diagonal;
                    solution_imag[workspace_offset + row] = residual_imag / diagonal;
                }

                double denominator = 0.0;
                for (size_t row = 0; row < dimension; ++row) {
                    const double value_real = solution_real[workspace_offset + row];
                    const double value_imag = solution_imag[workspace_offset + row];
                    denominator += value_real * value_real + value_imag * value_imag;
                }
                spectrum[angle_index] =
                    denominator > 0.0 ? 1.0 / denominator : -1.0;
            });
        });
        queue.wait_and_throw();
    }
}

} // namespace beamforming
