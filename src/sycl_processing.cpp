#include "sycl_processing.hpp"
#include <sycl/sycl.hpp>
#include <cmath>
#include <stdexcept>

namespace beamforming {

void generateReceivedSignalsSYCL(
    const std::vector<Sensor>& sensors,
    const std::vector<double>& delays_s,
    size_t snapshot_count,
    double sampling_rate,
    double signal_frequency,
    double source_angle_deg,
    double wavenumber,
    double amplitude,
    double complex_noise_std,
    double real_noise_std,
    const std::vector<double>& noise_real,
    const std::vector<double>& noise_imag,
    const std::vector<double>& waveform_noise,
    std::vector<double>& snapshots_real,
    std::vector<double>& snapshots_imag,
    std::vector<double>& waveforms) {
    const size_t sensor_count = sensors.size();
    const size_t sample_count = sensor_count * snapshot_count;
    if (sensor_count == 0 || snapshot_count == 0 || delays_s.size() != sensor_count
        || noise_real.size() != sample_count || noise_imag.size() != sample_count
        || waveform_noise.size() != sample_count) {
        throw std::invalid_argument("SYCL signal-generation inputs have inconsistent dimensions.");
    }

    std::vector<double> x(sensor_count);
    std::vector<double> y(sensor_count);
    for (size_t sensor = 0; sensor < sensor_count; ++sensor) {
        x[sensor] = sensors[sensor].x;
        y[sensor] = sensors[sensor].y;
    }

    snapshots_real.resize(sample_count);
    snapshots_imag.resize(sample_count);
    waveforms.resize(sample_count);
    const double theta = source_angle_deg * (3.14159265358979323846 / 180.0);
    const double ux = std::cos(theta);
    const double uy = std::sin(theta);
    sycl::queue queue;
    {
        sycl::buffer<double, 1> x_buffer(x.data(), sycl::range<1>(sensor_count));
        sycl::buffer<double, 1> y_buffer(y.data(), sycl::range<1>(sensor_count));
        sycl::buffer<double, 1> delay_buffer(delays_s.data(), sycl::range<1>(sensor_count));
        sycl::buffer<double, 1> noise_real_buffer(noise_real.data(), sycl::range<1>(sample_count));
        sycl::buffer<double, 1> noise_imag_buffer(noise_imag.data(), sycl::range<1>(sample_count));
        sycl::buffer<double, 1> waveform_noise_buffer(
            waveform_noise.data(), sycl::range<1>(sample_count));
        sycl::buffer<double, 1> snapshot_real_buffer(
            snapshots_real.data(), sycl::range<1>(sample_count));
        sycl::buffer<double, 1> snapshot_imag_buffer(
            snapshots_imag.data(), sycl::range<1>(sample_count));
        sycl::buffer<double, 1> waveform_buffer(waveforms.data(), sycl::range<1>(sample_count));

        queue.submit([&](sycl::handler& handler) {
            const auto x_values = x_buffer.get_access<sycl::access::mode::read>(handler);
            const auto y_values = y_buffer.get_access<sycl::access::mode::read>(handler);
            const auto delays = delay_buffer.get_access<sycl::access::mode::read>(handler);
            const auto random_real = noise_real_buffer.get_access<sycl::access::mode::read>(handler);
            const auto random_imag = noise_imag_buffer.get_access<sycl::access::mode::read>(handler);
            const auto random_wave = waveform_noise_buffer.get_access<sycl::access::mode::read>(handler);
            const auto output_real =
                snapshot_real_buffer.get_access<sycl::access::mode::write>(handler);
            const auto output_imag =
                snapshot_imag_buffer.get_access<sycl::access::mode::write>(handler);
            const auto output_wave = waveform_buffer.get_access<sycl::access::mode::write>(handler);

            handler.parallel_for(sycl::range<1>(sample_count), [=](sycl::id<1> id) {
                const size_t index = id[0];
                const size_t sensor = index / snapshot_count;
                const size_t snapshot = index % snapshot_count;
                const double time = static_cast<double>(snapshot) / sampling_rate;
                const double projection = x_values[sensor] * ux + y_values[sensor] * uy;
                const double phase = -wavenumber * projection;
                const double envelope_phase = 2.0 * 3.14159265358979323846 * 50.0 * time;
                const double signal_real = amplitude * sycl::cos(envelope_phase);
                const double signal_imag = amplitude * sycl::sin(envelope_phase);
                const double steering_real = sycl::cos(phase);
                const double steering_imag = sycl::sin(phase);

                output_real[index] =
                    steering_real * signal_real - steering_imag * signal_imag
                    + random_real[index] * complex_noise_std;
                output_imag[index] =
                    steering_real * signal_imag + steering_imag * signal_real
                    + random_imag[index] * complex_noise_std;
                output_wave[index] = amplitude * sycl::cos(
                    2.0 * 3.14159265358979323846 * signal_frequency
                    * (time - delays[sensor]))
                    + random_wave[index] * real_noise_std;
            });
        });
        queue.wait_and_throw();
    }
}

void computeCovarianceSYCL(
    const std::vector<std::vector<double>>& snapshots_real,
    const std::vector<std::vector<double>>& snapshots_imag,
    std::vector<std::vector<double>>& covariance_real,
    std::vector<std::vector<double>>& covariance_imag) {
    const size_t sensor_count = snapshots_real.size();
    if (sensor_count == 0 || snapshots_imag.size() != sensor_count
        || snapshots_real[0].empty()) {
        throw std::invalid_argument("SYCL covariance requires non-empty matching snapshots.");
    }
    const size_t snapshot_count = snapshots_real[0].size();
    std::vector<double> input_real(sensor_count * snapshot_count);
    std::vector<double> input_imag(sensor_count * snapshot_count);
    for (size_t sensor = 0; sensor < sensor_count; ++sensor) {
        if (snapshots_real[sensor].size() != snapshot_count
            || snapshots_imag[sensor].size() != snapshot_count) {
            throw std::invalid_argument("SYCL covariance snapshots must be rectangular.");
        }
        for (size_t snapshot = 0; snapshot < snapshot_count; ++snapshot) {
            const size_t index = sensor * snapshot_count + snapshot;
            input_real[index] = snapshots_real[sensor][snapshot];
            input_imag[index] = snapshots_imag[sensor][snapshot];
        }
    }

    std::vector<double> output_real(sensor_count * sensor_count);
    std::vector<double> output_imag(sensor_count * sensor_count);
    sycl::queue queue;
    {
        sycl::buffer<double, 1> input_real_buffer(
            input_real.data(), sycl::range<1>(input_real.size()));
        sycl::buffer<double, 1> input_imag_buffer(
            input_imag.data(), sycl::range<1>(input_imag.size()));
        sycl::buffer<double, 1> output_real_buffer(
            output_real.data(), sycl::range<1>(output_real.size()));
        sycl::buffer<double, 1> output_imag_buffer(
            output_imag.data(), sycl::range<1>(output_imag.size()));

        queue.submit([&](sycl::handler& handler) {
            const auto real = input_real_buffer.get_access<sycl::access::mode::read>(handler);
            const auto imag = input_imag_buffer.get_access<sycl::access::mode::read>(handler);
            const auto result_real =
                output_real_buffer.get_access<sycl::access::mode::write>(handler);
            const auto result_imag =
                output_imag_buffer.get_access<sycl::access::mode::write>(handler);

            handler.parallel_for(
                sycl::range<1>(sensor_count * sensor_count), [=](sycl::id<1> id) {
                    const size_t row = id[0] / sensor_count;
                    const size_t column = id[0] % sensor_count;
                    double sum_real = 0.0;
                    double sum_imag = 0.0;
                    for (size_t snapshot = 0; snapshot < snapshot_count; ++snapshot) {
                        const size_t row_index = row * snapshot_count + snapshot;
                        const size_t column_index = column * snapshot_count + snapshot;
                        sum_real += real[row_index] * real[column_index]
                            + imag[row_index] * imag[column_index];
                        sum_imag += imag[row_index] * real[column_index]
                            - real[row_index] * imag[column_index];
                    }
                    const size_t output_index = row * sensor_count + column;
                    result_real[output_index] = sum_real / static_cast<double>(snapshot_count);
                    result_imag[output_index] = sum_imag / static_cast<double>(snapshot_count);
                });
        });
        queue.wait_and_throw();
    }

    covariance_real.assign(sensor_count, std::vector<double>(sensor_count));
    covariance_imag.assign(sensor_count, std::vector<double>(sensor_count));
    for (size_t row = 0; row < sensor_count; ++row) {
        for (size_t column = 0; column < sensor_count; ++column) {
            const size_t index = row * sensor_count + column;
            covariance_real[row][column] = output_real[index];
            covariance_imag[row][column] = output_imag[index];
        }
    }
}

void computeBartlettSpectrumSYCL(
    const std::vector<Sensor>& sensors,
    const std::vector<std::vector<double>>& covariance_real,
    const std::vector<std::vector<double>>& covariance_imag,
    const std::vector<double>& scan_angles_deg,
    double wavenumber,
    std::vector<double>& powers) {
    const size_t sensor_count = sensors.size();
    const size_t angle_count = scan_angles_deg.size();
    if (sensor_count == 0 || covariance_real.size() != sensor_count
        || covariance_imag.size() != sensor_count || powers.size() != angle_count) {
        throw std::invalid_argument("SYCL Bartlett inputs have inconsistent dimensions.");
    }
    for (size_t row = 0; row < sensor_count; ++row) {
        if (covariance_real[row].size() != sensor_count
            || covariance_imag[row].size() != sensor_count) {
            throw std::invalid_argument("SYCL Bartlett requires a square covariance matrix.");
        }
    }

    std::vector<double> x(sensor_count);
    std::vector<double> y(sensor_count);
    std::vector<double> matrix_real(sensor_count * sensor_count);
    std::vector<double> matrix_imag(sensor_count * sensor_count);
    for (size_t row = 0; row < sensor_count; ++row) {
        x[row] = sensors[row].x;
        y[row] = sensors[row].y;
        for (size_t column = 0; column < sensor_count; ++column) {
            const size_t index = row * sensor_count + column;
            matrix_real[index] = covariance_real[row][column];
            matrix_imag[index] = covariance_imag[row][column];
        }
    }

    std::vector<double> steering_real(angle_count * sensor_count);
    std::vector<double> steering_imag(angle_count * sensor_count);
    sycl::queue queue;
    {
        sycl::buffer<double, 1> x_buffer(x.data(), sycl::range<1>(sensor_count));
        sycl::buffer<double, 1> y_buffer(y.data(), sycl::range<1>(sensor_count));
        sycl::buffer<double, 1> matrix_real_buffer(
            matrix_real.data(), sycl::range<1>(matrix_real.size()));
        sycl::buffer<double, 1> matrix_imag_buffer(
            matrix_imag.data(), sycl::range<1>(matrix_imag.size()));
        sycl::buffer<double, 1> angles_buffer(
            scan_angles_deg.data(), sycl::range<1>(angle_count));
        sycl::buffer<double, 1> steering_real_buffer(
            steering_real.data(), sycl::range<1>(steering_real.size()));
        sycl::buffer<double, 1> steering_imag_buffer(
            steering_imag.data(), sycl::range<1>(steering_imag.size()));
        sycl::buffer<double, 1> powers_buffer(
            powers.data(), sycl::range<1>(angle_count));

        queue.submit([&](sycl::handler& handler) {
            const auto x_values = x_buffer.get_access<sycl::access::mode::read>(handler);
            const auto y_values = y_buffer.get_access<sycl::access::mode::read>(handler);
            const auto angles = angles_buffer.get_access<sycl::access::mode::read>(handler);
            const auto output_real =
                steering_real_buffer.get_access<sycl::access::mode::write>(handler);
            const auto output_imag =
                steering_imag_buffer.get_access<sycl::access::mode::write>(handler);
            handler.parallel_for(
                sycl::range<2>(angle_count, sensor_count), [=](sycl::id<2> id) {
                    const size_t angle = id[0];
                    const size_t sensor = id[1];
                    const double theta = angles[angle]
                        * (3.14159265358979323846 / 180.0);
                    const double projection = x_values[sensor] * sycl::cos(theta)
                        + y_values[sensor] * sycl::sin(theta);
                    const double phase = -wavenumber * projection;
                    const size_t index = angle * sensor_count + sensor;
                    output_real[index] = sycl::cos(phase);
                    output_imag[index] = sycl::sin(phase);
                });
        });

        queue.submit([&](sycl::handler& handler) {
            const auto real = matrix_real_buffer.get_access<sycl::access::mode::read>(handler);
            const auto imag = matrix_imag_buffer.get_access<sycl::access::mode::read>(handler);
            const auto steering_r =
                steering_real_buffer.get_access<sycl::access::mode::read>(handler);
            const auto steering_i =
                steering_imag_buffer.get_access<sycl::access::mode::read>(handler);
            const auto spectrum =
                powers_buffer.get_access<sycl::access::mode::write>(handler);

            handler.parallel_for(sycl::range<1>(angle_count), [=](sycl::id<1> id) {
                const size_t angle = id[0];
                double power = 0.0;
                for (size_t row = 0; row < sensor_count; ++row) {
                    const size_t row_steer = angle * sensor_count + row;
                    for (size_t column = 0; column < sensor_count; ++column) {
                        const size_t matrix_index = row * sensor_count + column;
                        const size_t column_steer = angle * sensor_count + column;
                        const double value_real =
                            real[matrix_index] * steering_r[column_steer]
                            - imag[matrix_index] * steering_i[column_steer];
                        const double value_imag =
                            real[matrix_index] * steering_i[column_steer]
                            + imag[matrix_index] * steering_r[column_steer];
                        power += steering_r[row_steer] * value_real
                            + steering_i[row_steer] * value_imag;
                    }
                }
                const double normalized = power
                    / (static_cast<double>(sensor_count) * static_cast<double>(sensor_count));
                spectrum[angle] = normalized > 0.0 ? normalized : 0.0;
            });
        });
        queue.wait_and_throw();
    }
}

} // namespace beamforming
