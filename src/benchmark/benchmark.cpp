#include "benchmark.hpp"
#include "cpu_pipeline.hpp"
#include "gpu_pipeline.hpp"
#include "gpu_memory.hpp"
#include "device_manager.hpp"
#include "signal_generator.hpp"
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace sycluca {

namespace {

double angularError(double a, double b) {
    const double difference = std::abs(a - b);
    return std::min(difference, 360.0 - difference);
}

std::string timestamp() {
    const std::time_t now = std::time(nullptr);
    char buffer[32];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ",
                  std::gmtime(&now));
    return buffer;
}

template <typename Function>
double timedMilliseconds(Function&& function) {
    const auto start = std::chrono::steady_clock::now();
    function();
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

}

int runBenchmark(const Configuration& base,
                 const std::string& sensor_option,
                 const std::string& csv_path,
                 const std::string& summary_path) {
#ifndef BEAMFORMING_ENABLE_SYCL
    std::filesystem::create_directories(std::filesystem::path(csv_path).parent_path());
    std::ofstream csv(csv_path);
    if (!csv) {
        std::cerr << "[ERROR] Could not create " << csv_path << "\n";
        return 1;
    }
    csv << "timestamp,ring_count,sensors_per_ring,total_sensors,algorithm,"
           "cpu_time_ms,gpu_kernel_time_ms,gpu_pipeline_time_ms,cpu_end_to_end_ms,"
           "gpu_end_to_end_ms,host_to_device_ms,device_to_host_ms,gpu_speedup,"
           "cpu_doa,gpu_doa,doa_error,numerical_valid\n";
    csv.close();
    std::ofstream summary(summary_path);
    if (summary) {
        summary << "Benchmark summary\n"
                << "GPU benchmark unavailable: this executable is not SYCL-enabled.\n"
                << "No fake GPU measurements were recorded.\n";
    }
    std::cerr << "[ERROR] Benchmark requires a SYCL-enabled build with a detected GPU.\n";
    return 1;
#else
    const auto gpu_devices = availableGpuDevices();
    if (gpu_devices.empty()) {
        std::cerr << "[ERROR] No SYCL GPU device is available. CPU was not substituted for GPU.\n";
        return 1;
    }

    std::vector<std::size_t> sensors;
    if (sensor_option == "all") {
        sensors = Configuration::supportedSensorCounts();
    } else {
        try {
            sensors.push_back(static_cast<std::size_t>(std::stoull(sensor_option)));
        } catch (...) {
            std::cerr << "[ERROR] Invalid --sensors-per-ring value: " << sensor_option << "\n";
            return 1;
        }
    }

    const std::filesystem::path csv_file(csv_path);
    if (!csv_file.parent_path().empty()) {
        std::filesystem::create_directories(csv_file.parent_path());
    }
    std::ofstream csv(csv_file);
    if (!csv) {
        std::cerr << "[ERROR] Could not create " << csv_path << "\n";
        return 1;
    }
    csv << "timestamp,ring_count,sensors_per_ring,total_sensors,algorithm,"
           "cpu_time_ms,gpu_kernel_time_ms,gpu_pipeline_time_ms,cpu_end_to_end_ms,"
           "gpu_end_to_end_ms,host_to_device_ms,device_to_host_ms,gpu_speedup,"
           "cpu_doa,gpu_doa,doa_error,numerical_valid\n";
    csv << std::fixed << std::setprecision(6);

    std::vector<std::size_t> failure_limit;
    std::ofstream summary(summary_path);
    summary << "SYCL cylindrical UCA benchmark summary\n";
    summary << "GPU device: " << gpu_devices.front().name << "\n";

    bool all_valid = true;
    for (const std::size_t sensors_per_ring : sensors) {
        Configuration config = base;
        config.sensors_per_ring = sensors_per_ring;
        config.ring_count = 7;
        std::string validation_error;
        if (!config.validate(validation_error)) {
            summary << "FAILED " << config.totalSensors() << ": " << validation_error << "\n";
            all_valid = false;
            continue;
        }

        try {
            SensorArray array(config);
            if (!array.validate()) {
                throw std::runtime_error("Sensor geometry validation failed");
            }
            array.exportCsv("data/sensor_positions.csv");

            const ComplexMatrix observations =
                SignalGenerator::generate(array, config, 0x5A7CULL);
            (void)runGpuPipeline(array, config, observations);

            const std::vector<std::string> algorithms =
                {"covariance", "bartlett", "mvdr", "music", "pipeline"};
            for (const std::string& algorithm : algorithms) {
                std::vector<double> cpu_samples;
                std::vector<double> gpu_kernel_samples;
                std::vector<double> gpu_pipeline_samples;
                std::vector<double> h2d_samples;
                std::vector<double> d2h_samples;
                double cpu_doa = 0.0;
                double gpu_doa = 0.0;

                for (std::size_t iteration = 0; iteration < 3; ++iteration) {
                    double cpu_time = 0.0;
                    if (algorithm == "covariance") {
                        cpu_time = timedMilliseconds([&]() {
                            (void)Beamforming::covariance(observations);
                        });
                    } else if (algorithm == "bartlett") {
                        const auto covariance = Beamforming::covariance(observations);
                        cpu_time = timedMilliseconds([&]() {
                            const auto result = Beamforming::bartlett(array, covariance);
                            cpu_doa = result.estimated_azimuth;
                        });
                    } else if (algorithm == "mvdr") {
                        const auto covariance = Beamforming::covariance(observations);
                        cpu_time = timedMilliseconds([&]() {
                            const auto result = Beamforming::mvdr(array, covariance);
                            cpu_doa = result.estimated_azimuth;
                        });
                    } else if (algorithm == "music") {
                        const auto covariance = Beamforming::covariance(observations);
                        cpu_time = timedMilliseconds([&]() {
                            const auto result = Beamforming::music(array, covariance, 1);
                            cpu_doa = result.estimated_azimuth;
                        });
                    } else {
                        cpu_time = timedMilliseconds([&]() {
                            const auto result = runCpuPipeline(
                                array, config, 0x5A7CULL);
                            cpu_doa = result.bartlett.estimated_azimuth;
                        });
                    }

                    double gpu_time = 0.0;
                    double gpu_kernel_time = 0.0;
                    if (algorithm == "covariance" || algorithm == "bartlett"
                        || algorithm == "mvdr"
                        || algorithm == "pipeline") {
                        GpuPipelineResult gpu_result;
                        gpu_time = timedMilliseconds([&]() {
                            gpu_result = runGpuPipeline(array, config, observations);
                            if (algorithm == "mvdr") {
                                gpu_doa = gpu_result.mvdr.estimated_azimuth;
                            } else if (algorithm == "bartlett"
                                       || algorithm == "pipeline") {
                                gpu_doa = gpu_result.bartlett.estimated_azimuth;
                            }
                        });
                        gpu_pipeline_samples.push_back(gpu_time);
                        h2d_samples.push_back(gpu_result.h2d_ms);
                        d2h_samples.push_back(gpu_result.d2h_ms);
                        if (algorithm == "covariance") {
                            gpu_kernel_time = gpu_result.covariance_kernel_ms;
                        } else if (algorithm == "bartlett") {
                            gpu_kernel_time = gpu_result.bartlett_kernel_ms;
                        } else if (algorithm == "mvdr") {
                            gpu_kernel_time = gpu_result.mvdr_kernel_ms;
                        } else {
                            gpu_kernel_time = gpu_result.covariance_kernel_ms
                                + gpu_result.bartlett_kernel_ms
                                + gpu_result.mvdr_kernel_ms
                                - gpu_result.steering_kernel_ms;
                        }
                        gpu_kernel_samples.push_back(gpu_kernel_time);
                    } else {
                        gpu_time = 0.0;
                    }

                    cpu_samples.push_back(cpu_time);
                }

                double cpu_average = 0.0;
                for (double value : cpu_samples) cpu_average += value;
                cpu_average /= static_cast<double>(cpu_samples.size());

                double gpu_kernel_average = 0.0;
                for (double value : gpu_kernel_samples) {
                    gpu_kernel_average += value;
                }
                if (!gpu_kernel_samples.empty()) {
                    gpu_kernel_average /= static_cast<double>(gpu_kernel_samples.size());
                }
                double gpu_pipeline_average = 0.0;
                for (double value : gpu_pipeline_samples) {
                    gpu_pipeline_average += value;
                }
                if (!gpu_pipeline_samples.empty()) {
                    gpu_pipeline_average /= static_cast<double>(gpu_pipeline_samples.size());
                }
                double h2d_average = 0.0;
                for (double value : h2d_samples) h2d_average += value;
                if (!h2d_samples.empty()) {
                    h2d_average /= static_cast<double>(h2d_samples.size());
                }
                double d2h_average = 0.0;
                for (double value : d2h_samples) d2h_average += value;
                if (!d2h_samples.empty()) {
                    d2h_average /= static_cast<double>(d2h_samples.size());
                }

                const bool hybrid_music = algorithm == "music";
                const bool doa_validation_applicable =
                    algorithm == "bartlett" || algorithm == "mvdr"
                    || algorithm == "pipeline";
                const bool numerical_valid =
                    doa_validation_applicable
                    && std::isfinite(cpu_doa)
                    && std::isfinite(gpu_doa)
                    && angularError(cpu_doa, gpu_doa) <= 1.0;
                const double doa_error = !doa_validation_applicable
                    ? 0.0
                    : angularError(cpu_doa, gpu_doa);
                const bool complete_pipeline = algorithm == "pipeline";
                const double compared_gpu_time = complete_pipeline
                    ? gpu_pipeline_average : gpu_kernel_average;
                const double speedup = compared_gpu_time > 0.0
                    ? cpu_average / compared_gpu_time : 0.0;

                csv << timestamp() << ',' << config.ring_count << ','
                    << sensors_per_ring << ',' << config.totalSensors() << ','
                    << algorithm << ',' << cpu_average << ',';
                if (gpu_kernel_samples.empty()) {
                    csv << "NA,NA,NA,NA,NA,NA,NA,";
                } else {
                    csv << gpu_kernel_average << ',' << gpu_pipeline_average << ',';
                    if (complete_pipeline) {
                        csv << cpu_average << ',' << gpu_pipeline_average << ',';
                    } else {
                        csv << "NA,NA,";
                    }
                    csv << h2d_average << ',' << d2h_average << ',' << speedup << ',';
                }
                if (!doa_validation_applicable) {
                    csv << "NA,NA,NA,not_applicable\n";
                } else {
                    csv << cpu_doa << ',' << gpu_doa << ',' << doa_error << ','
                        << (numerical_valid ? "true" : "false") << '\n';
                }

                if (hybrid_music) {
                    summary << config.totalSensors() << " sensors, music: CPU "
                            << cpu_average
                            << " ms; GPU timing unavailable (no GPU eigensolver).\n";
                } else {
                    summary << config.totalSensors() << " sensors, " << algorithm
                            << ": CPU " << cpu_average << " ms, GPU kernel "
                            << gpu_kernel_average << " ms, GPU pipeline "
                            << gpu_pipeline_average << " ms, speedup " << speedup << "\n";
                }
            }
        } catch (const std::bad_alloc&) {
            summary << "FAILED " << config.totalSensors()
                    << ": memory allocation failure; estimate "
                    << gpuMemoryEstimate(config.totalSensors()) << "\n";
            all_valid = false;
        } catch (const std::exception& error) {
            summary << "FAILED " << config.totalSensors()
                    << ": " << error.what() << "\n";
            all_valid = false;
        }
    }

    csv.close();
    summary.close();
    std::cout << "[BENCHMARK] CSV: " << csv_path << "\n";
    std::cout << "[BENCHMARK] Summary: " << summary_path << "\n";
    return all_valid ? 0 : 1;
#endif
}

}
