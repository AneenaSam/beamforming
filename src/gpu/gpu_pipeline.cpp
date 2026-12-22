#include "gpu_pipeline.hpp"
#include "gpu_memory.hpp"
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <chrono>

#ifdef BEAMFORMING_ENABLE_SYCL
#include <sycl/sycl.hpp>
#endif

namespace sycluca {

#ifdef BEAMFORMING_ENABLE_SYCL
namespace {

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer(sycl::queue& queue, std::size_t count)
        : queue_(queue), pointer_(sycl::malloc_device<T>(count, queue)) {
        if (pointer_ == nullptr) {
            throw std::bad_alloc();
        }
    }

    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            sycl::free(pointer_, queue_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return pointer_; }

private:
    sycl::queue& queue_;
    T* pointer_;
};

double eventDurationMs(const sycl::event& event) {
    const auto start = event.get_profiling_info<
        sycl::info::event_profiling::command_start>();
    const auto end = event.get_profiling_info<
        sycl::info::event_profiling::command_end>();
    return static_cast<double>(end - start) / 1.0e6;
}

}
#endif

GpuPipelineResult runGpuPipeline(const SensorArray& array,
                                 const Configuration& config,
                                 const ComplexMatrix& observations) {
#ifndef BEAMFORMING_ENABLE_SYCL
    (void)array;
    (void)config;
    (void)observations;
    throw std::runtime_error("GPU execution requires a SYCL-enabled build");
#else
    const auto pipeline_start = std::chrono::steady_clock::now();
    const std::size_t M = observations.size();
    if (M != array.sensors().size() || M == 0 || observations.front().empty()) {
        throw std::invalid_argument("GPU observations do not match the sensor array");
    }
    const std::size_t N = observations.front().size();
    for (const auto& row : observations) {
        if (row.size() != N) {
            throw std::invalid_argument("GPU observations must form a rectangular matrix");
        }
    }
    const sycl::property_list queue_properties{
        sycl::property::queue::in_order{},
        sycl::property::queue::enable_profiling{}};
    sycl::queue queue(sycl::gpu_selector_v, queue_properties);
    const sycl::device device = queue.get_device();
    const std::size_t angle_count =
        static_cast<std::size_t>(std::ceil(
            (config.scan_end_deg - config.scan_start_deg) / config.scan_step_deg));
    const std::size_t input_count = M * N;
    const std::size_t matrix_count = M * M;
    const std::size_t matrix_bytes = 2 * matrix_count * sizeof(float);
    const std::size_t required_bytes =
        (2 * input_count + 2 * matrix_count + 3 * M + 2 * angle_count
         + 11 * angle_count * M) * sizeof(float);
    if (matrix_bytes > device.get_info<sycl::info::device::max_mem_alloc_size>()
        || required_bytes > device.get_info<sycl::info::device::global_mem_size>()) {
        throw std::runtime_error(
            "GPU memory estimate exceeds device allocation or global-memory limits");
    }

    DeviceBuffer<float> real_buffer(queue, input_count);
    DeviceBuffer<float> imag_buffer(queue, input_count);
    DeviceBuffer<float> covariance_real_buffer(queue, matrix_count);
    DeviceBuffer<float> covariance_imag_buffer(queue, matrix_count);
    DeviceBuffer<float> x_buffer(queue, M);
    DeviceBuffer<float> y_buffer(queue, M);
    DeviceBuffer<float> z_buffer(queue, M);
    DeviceBuffer<float> bartlett_buffer(queue, angle_count);
    DeviceBuffer<float> mvdr_buffer(queue, angle_count);
    DeviceBuffer<float> steering_real_buffer(queue, angle_count * M);
    DeviceBuffer<float> steering_imag_buffer(queue, angle_count * M);
    DeviceBuffer<float> bartlett_rows_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_x_real_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_x_imag_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_r_real_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_r_imag_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_p_real_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_p_imag_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_ap_real_buffer(queue, angle_count * M);
    DeviceBuffer<float> mvdr_ap_imag_buffer(queue, angle_count * M);
    float* real_device = real_buffer.get();
    float* imag_device = imag_buffer.get();
    float* covariance_real = covariance_real_buffer.get();
    float* covariance_imag = covariance_imag_buffer.get();
    float* x_device = x_buffer.get();
    float* y_device = y_buffer.get();
    float* z_device = z_buffer.get();
    float* bartlett_power = bartlett_buffer.get();
    float* mvdr_power = mvdr_buffer.get();
    float* steering_real = steering_real_buffer.get();
    float* steering_imag = steering_imag_buffer.get();
    float* bartlett_rows = bartlett_rows_buffer.get();
    float* mvdr_x_real = mvdr_x_real_buffer.get();
    float* mvdr_x_imag = mvdr_x_imag_buffer.get();
    float* mvdr_r_real = mvdr_r_real_buffer.get();
    float* mvdr_r_imag = mvdr_r_imag_buffer.get();
    float* mvdr_p_real = mvdr_p_real_buffer.get();
    float* mvdr_p_imag = mvdr_p_imag_buffer.get();
    float* mvdr_ap_real = mvdr_ap_real_buffer.get();
    float* mvdr_ap_imag = mvdr_ap_imag_buffer.get();
    std::vector<float> real(input_count);
    std::vector<float> imag(input_count);
    for (std::size_t sensor = 0; sensor < M; ++sensor) {
        for (std::size_t snapshot = 0; snapshot < N; ++snapshot) {
            const std::size_t index = sensor * N + snapshot;
            real[index] = observations[sensor][snapshot].real();
            imag[index] = observations[sensor][snapshot].imag();
        }
    }
    std::vector<sycl::event> h2d_events;
    h2d_events.push_back(queue.memcpy(
        real_device, real.data(), input_count * sizeof(float)));
    h2d_events.push_back(queue.memcpy(
        imag_device, imag.data(), input_count * sizeof(float)));
    std::vector<float> sensor_x(M), sensor_y(M), sensor_z(M);
    for (std::size_t sensor = 0; sensor < M; ++sensor) {
        sensor_x[sensor] = static_cast<float>(array.sensors()[sensor].x);
        sensor_y[sensor] = static_cast<float>(array.sensors()[sensor].y);
        sensor_z[sensor] = static_cast<float>(array.sensors()[sensor].z);
    }
    h2d_events.push_back(queue.memcpy(x_device, sensor_x.data(), M * sizeof(float)));
    h2d_events.push_back(queue.memcpy(y_device, sensor_y.data(), M * sizeof(float)));
    h2d_events.push_back(queue.memcpy(z_device, sensor_z.data(), M * sizeof(float)));
    const sycl::event covariance_event = queue.parallel_for(
        sycl::range<1>(M * M), [=](sycl::id<1> id) {
        const std::size_t i = id[0] / M;
        const std::size_t j = id[0] % M;
        float sum_real = 0.0f;
        float sum_imag = 0.0f;
        for (std::size_t snapshot = 0; snapshot < N; ++snapshot) {
            const std::size_t a = i * N + snapshot;
            const std::size_t b = j * N + snapshot;
            sum_real += real_device[a] * real_device[b]
                      + imag_device[a] * imag_device[b];
            sum_imag += imag_device[a] * real_device[b]
                      - real_device[a] * imag_device[b];
        }
        covariance_real[i * M + j] = sum_real / static_cast<float>(N);
        covariance_imag[i * M + j] = sum_imag / static_cast<float>(N);
    });

    const float pi = 3.14159265358979323846f;
    const float wavelength = static_cast<float>(
        config.speed_of_sound / config.signal_frequency);
    const float wavenumber = 2.0f * pi / wavelength;
    const float elevation = static_cast<float>(
        config.source_elevation_deg * pi / 180.0);

    const sycl::event steering_event = queue.parallel_for(
        sycl::range<1>(angle_count * M), [=](sycl::id<1> id) {
        const std::size_t angle_index = id[0] / M;
        const std::size_t sensor = id[0] % M;
        const float angle = static_cast<float>(
            config.scan_start_deg + angle_index * config.scan_step_deg);
        const float azimuth = angle * pi / 180.0f;
        const float ux = sycl::cos(elevation) * sycl::cos(azimuth);
        const float uy = sycl::cos(elevation) * sycl::sin(azimuth);
        const float uz = sycl::sin(elevation);
        const float phase = wavenumber
            * (x_device[sensor] * ux + y_device[sensor] * uy
               + z_device[sensor] * uz);
        const std::size_t index = angle_index * M + sensor;
        steering_real[index] = sycl::cos(phase);
        steering_imag[index] = sycl::sin(phase);
    });

    const sycl::event bartlett_rows_event = queue.parallel_for(
        sycl::range<1>(angle_count * M), [=](sycl::id<1> id) {
        const std::size_t angle_index = id[0] / M;
        const std::size_t row = id[0] % M;
        const std::size_t steering_offset = angle_index * M;
        float row_real = 0.0f;
        float row_imag = 0.0f;
        for (std::size_t column = 0; column < M; ++column) {
            const std::size_t matrix_index = row * M + column;
            const std::size_t steering_index = steering_offset + column;
            row_real += covariance_real[matrix_index] * steering_real[steering_index]
                      - covariance_imag[matrix_index] * steering_imag[steering_index];
            row_imag += covariance_real[matrix_index] * steering_imag[steering_index]
                      + covariance_imag[matrix_index] * steering_real[steering_index];
        }
        const std::size_t row_index = angle_index * M + row;
        bartlett_rows[row_index] =
            steering_real[steering_offset + row] * row_real
            + steering_imag[steering_offset + row] * row_imag;
    });

    const sycl::event bartlett_event = queue.parallel_for(
        sycl::range<1>(angle_count), [=](sycl::id<1> id) {
        const std::size_t angle_index = id[0];
        float sum = 0.0f;
        for (std::size_t row = 0; row < M; ++row) {
            sum += bartlett_rows[angle_index * M + row];
        }
        bartlett_power[angle_index] =
            sum / (static_cast<float>(M) * static_cast<float>(M));
    });

    constexpr std::size_t mvdr_work_group_size = 128;
    const sycl::event mvdr_event = queue.submit([&](sycl::handler& handler) {
        sycl::local_accessor<float, 1> reduction_scratch(
            sycl::range<1>(mvdr_work_group_size), handler);
        handler.parallel_for(
            sycl::nd_range<2>(
                sycl::range<2>(angle_count, mvdr_work_group_size),
                sycl::range<2>(1, mvdr_work_group_size)),
            [=](sycl::nd_item<2> item) {
                const std::size_t angle_index = item.get_group(0);
                const std::size_t lane = item.get_local_id(1);
                const std::size_t workspace = angle_index * M;

                for (std::size_t i = lane; i < M; i += mvdr_work_group_size) {
                    mvdr_x_real[workspace + i] = 0.0f;
                    mvdr_x_imag[workspace + i] = 0.0f;
                    mvdr_r_real[workspace + i] = steering_real[workspace + i];
                    mvdr_r_imag[workspace + i] = steering_imag[workspace + i];
                    mvdr_p_real[workspace + i] = steering_real[workspace + i];
                    mvdr_p_imag[workspace + i] = steering_imag[workspace + i];
                }

                float residual_norm = 0.0f;
                for (std::size_t i = lane; i < M; i += mvdr_work_group_size) {
                    residual_norm += mvdr_r_real[workspace + i]
                                     * mvdr_r_real[workspace + i]
                                   + mvdr_r_imag[workspace + i]
                                     * mvdr_r_imag[workspace + i];
                }
                reduction_scratch[lane] = residual_norm;
                item.barrier();
                for (std::size_t stride = mvdr_work_group_size / 2;
                     stride > 0; stride /= 2) {
                    if (lane < stride) {
                        reduction_scratch[lane] += reduction_scratch[lane + stride];
                    }
                    item.barrier();
                }
                float residual_norm_old = reduction_scratch[0];
                item.barrier();

                for (std::size_t iteration = 0; iteration < 12; ++iteration) {
                    float local_denominator = 0.0f;
                    for (std::size_t i = lane; i < M; i += mvdr_work_group_size) {
                        float ap_real = 1e-3f * mvdr_p_real[workspace + i];
                        float ap_imag = 1e-3f * mvdr_p_imag[workspace + i];
                        for (std::size_t j = 0; j < M; ++j) {
                            const std::size_t index = i * M + j;
                            ap_real += covariance_real[index]
                                         * mvdr_p_real[workspace + j]
                                     - covariance_imag[index]
                                         * mvdr_p_imag[workspace + j];
                            ap_imag += covariance_real[index]
                                         * mvdr_p_imag[workspace + j]
                                     + covariance_imag[index]
                                         * mvdr_p_real[workspace + j];
                        }
                        mvdr_ap_real[workspace + i] = ap_real;
                        mvdr_ap_imag[workspace + i] = ap_imag;
                        local_denominator += mvdr_p_real[workspace + i] * ap_real
                                           + mvdr_p_imag[workspace + i] * ap_imag;
                    }

                    reduction_scratch[lane] = local_denominator;
                    item.barrier();
                    for (std::size_t stride = mvdr_work_group_size / 2;
                         stride > 0; stride /= 2) {
                        if (lane < stride) {
                            reduction_scratch[lane] += reduction_scratch[lane + stride];
                        }
                        item.barrier();
                    }
                    const float denominator = reduction_scratch[0];
                    item.barrier();
                    const float alpha = residual_norm_old / denominator;

                    float local_residual_norm = 0.0f;
                    for (std::size_t i = lane; i < M; i += mvdr_work_group_size) {
                        mvdr_x_real[workspace + i] +=
                            alpha * mvdr_p_real[workspace + i];
                        mvdr_x_imag[workspace + i] +=
                            alpha * mvdr_p_imag[workspace + i];
                        mvdr_r_real[workspace + i] -=
                            alpha * mvdr_ap_real[workspace + i];
                        mvdr_r_imag[workspace + i] -=
                            alpha * mvdr_ap_imag[workspace + i];
                        local_residual_norm +=
                            mvdr_r_real[workspace + i] * mvdr_r_real[workspace + i]
                          + mvdr_r_imag[workspace + i] * mvdr_r_imag[workspace + i];
                    }

                    reduction_scratch[lane] = local_residual_norm;
                    item.barrier();
                    for (std::size_t stride = mvdr_work_group_size / 2;
                         stride > 0; stride /= 2) {
                        if (lane < stride) {
                            reduction_scratch[lane] += reduction_scratch[lane + stride];
                        }
                        item.barrier();
                    }
                    const float residual_norm_new = reduction_scratch[0];
                    item.barrier();
                    if (residual_norm_new < 1e-8f) {
                        residual_norm_old = residual_norm_new;
                        break;
                    }

                    const float beta = residual_norm_new / residual_norm_old;
                    for (std::size_t i = lane; i < M; i += mvdr_work_group_size) {
                        mvdr_p_real[workspace + i] =
                            mvdr_r_real[workspace + i]
                            + beta * mvdr_p_real[workspace + i];
                        mvdr_p_imag[workspace + i] =
                            mvdr_r_imag[workspace + i]
                            + beta * mvdr_p_imag[workspace + i];
                    }
                    item.barrier();
                    residual_norm_old = residual_norm_new;
                }

                float local_output_denominator = 0.0f;
                for (std::size_t i = lane; i < M; i += mvdr_work_group_size) {
                    local_output_denominator +=
                        steering_real[workspace + i] * mvdr_x_real[workspace + i]
                      + steering_imag[workspace + i] * mvdr_x_imag[workspace + i];
                }
                reduction_scratch[lane] = local_output_denominator;
                item.barrier();
                for (std::size_t stride = mvdr_work_group_size / 2;
                     stride > 0; stride /= 2) {
                    if (lane < stride) {
                        reduction_scratch[lane] += reduction_scratch[lane + stride];
                    }
                    item.barrier();
                }
                if (lane == 0) {
                    const float denominator = reduction_scratch[0];
                    mvdr_power[angle_index] =
                        denominator > 0.0f ? 1.0f / denominator : 0.0f;
                }
            });
    });

    std::vector<float> bartlett_result(angle_count);
    std::vector<float> mvdr_result(angle_count);
    std::vector<sycl::event> d2h_events;
    d2h_events.push_back(queue.memcpy(bartlett_result.data(), bartlett_power,
                                      angle_count * sizeof(float)));
    d2h_events.push_back(queue.memcpy(mvdr_result.data(), mvdr_power,
                                      angle_count * sizeof(float)));
    queue.wait_and_throw();

    GpuPipelineResult result;
    for (const sycl::event& event : h2d_events) {
        result.h2d_ms += eventDurationMs(event);
    }
    for (const sycl::event& event : d2h_events) {
        result.d2h_ms += eventDurationMs(event);
    }
    result.covariance_kernel_ms = eventDurationMs(covariance_event);
    result.steering_kernel_ms = eventDurationMs(steering_event);
    result.bartlett_kernel_ms = eventDurationMs(steering_event)
        + eventDurationMs(bartlett_rows_event)
        + eventDurationMs(bartlett_event);
    result.mvdr_kernel_ms = result.steering_kernel_ms + eventDurationMs(mvdr_event);
    result.bartlett.angles.reserve(angle_count);
    result.bartlett.power.reserve(angle_count);
    result.mvdr.angles.reserve(angle_count);
    result.mvdr.power.reserve(angle_count);
    std::size_t bartlett_peak = 0;
    std::size_t mvdr_peak = 0;
    for (std::size_t angle_index = 0; angle_index < angle_count; ++angle_index) {
        const double angle = config.scan_start_deg
                           + angle_index * config.scan_step_deg;
        result.bartlett.angles.push_back(angle);
        result.bartlett.power.push_back(bartlett_result[angle_index]);
        result.mvdr.angles.push_back(angle);
        result.mvdr.power.push_back(mvdr_result[angle_index]);
        if (bartlett_result[angle_index] > bartlett_result[bartlett_peak]) {
            bartlett_peak = angle_index;
        }
        if (mvdr_result[angle_index] > mvdr_result[mvdr_peak]) {
            mvdr_peak = angle_index;
        }
    }
    result.bartlett.estimated_azimuth = result.bartlett.angles[bartlett_peak];
    result.mvdr.estimated_azimuth = result.mvdr.angles[mvdr_peak];
    result.pipeline_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - pipeline_start).count();
    result.status = "GPU covariance, Bartlett, and MVDR kernels completed";

    return result;
#endif
}

}
