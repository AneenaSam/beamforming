#include "benchmark.hpp"
#include "cpu_pipeline.hpp"
#include "gpu_pipeline.hpp"
#include "device_manager.hpp"
#include "sensor_array.hpp"
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <chrono>

namespace {

std::size_t parsePositive(const std::string& value, const char* name) {
    std::size_t parsed = 0;
    try {
        parsed = static_cast<std::size_t>(std::stoull(value));
    } catch (...) {
        throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    if (parsed == 0) {
        throw std::invalid_argument(std::string(name) + " must be greater than zero");
    }
    return parsed;
}

}

int main(int argc, char* argv[]) {
    sycluca::Configuration config;
    std::string mode = "cpu";
    std::string algorithm = "all";
    std::string sensors_option = "72";

    try {
        for (int index = 1; index < argc; ++index) {
            const std::string argument = argv[index];
            if (argument == "--mode" && index + 1 < argc) {
                mode = argv[++index];
            } else if (argument == "--algorithm" && index + 1 < argc) {
                algorithm = argv[++index];
            } else if (argument == "--sensors-per-ring" && index + 1 < argc) {
                sensors_option = argv[++index];
                config.sensors_per_ring = parsePositive(sensors_option,
                                                         "--sensors-per-ring");
            } else if (argument == "--sensors" && index + 1 < argc) {
                sensors_option = argv[++index];
            } else if (argument == "--rings" && index + 1 < argc) {
                config.ring_count = parsePositive(argv[++index], "--rings");
            } else if (argument == "--angle" && index + 1 < argc) {
                config.source_azimuth_deg = std::stod(argv[++index]);
            } else if (argument == "--elevation" && index + 1 < argc) {
                config.source_elevation_deg = std::stod(argv[++index]);
            } else {
                throw std::invalid_argument("Unknown argument: " + argument);
            }
        }

        std::string validation_error;
        if (!config.validate(validation_error)) {
            throw std::invalid_argument(validation_error);
        }

        std::filesystem::create_directories("data");
        std::filesystem::create_directories("results");

        if (mode == "benchmark") {
            return sycluca::runBenchmark(
                config, sensors_option,
                "results/benchmark.csv",
                "results/benchmark_summary.txt");
        }

        sycluca::SensorArray array(config);
        array.exportCsv("data/sensor_positions.csv");

        if (mode == "geometry") {
            std::cout << "[GEOMETRY] Exported " << config.totalSensors()
                      << " sensor positions.\n";
            return 0;
        }

        if (mode == "cpu") {
            const auto result = sycluca::runCpuPipeline(array, config, 0x5A7CULL);
            std::cout << "[CPU] Total sensors: " << config.totalSensors() << "\n";
            std::cout << "[CPU] Bartlett azimuth: "
                      << result.bartlett.estimated_azimuth << " degrees\n";
            std::cout << "[CPU] MUSIC azimuth: "
                      << result.music.estimated_azimuth << " degrees\n";
            std::cout << "[CPU] MVDR azimuth: "
                      << result.mvdr.estimated_azimuth << " degrees\n";
            if (algorithm == "bartlett" || algorithm == "mvdr") {
                const auto observations =
                    sycluca::SignalGenerator::generate(array, config, 0x5A7CULL);
                const auto covariance =
                    sycluca::Beamforming::covariance(observations);
                const auto start = std::chrono::steady_clock::now();
                if (algorithm == "bartlett") {
                    (void)sycluca::Beamforming::bartlett(array, covariance);
                } else {
                    (void)sycluca::Beamforming::mvdr(array, covariance);
                }
                const double elapsed = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                std::cout << "[CPU " << algorithm << "] "
                          << elapsed << " ms\n";
#ifdef BEAMFORMING_ENABLE_SYCL
                std::cout << "[GPU " << algorithm
                          << "] not run in CPU mode; use --mode gpu or benchmark\n";
#else
                std::cout << "[GPU " << algorithm
                          << "] unavailable: no SYCL GPU device in native build\n";
#endif
            }
            return 0;
        }

        if (mode == "gpu") {
#ifdef BEAMFORMING_ENABLE_SYCL
            const auto gpu_devices = sycluca::availableGpuDevices();
            if (gpu_devices.empty()) {
                std::cerr << "[ERROR] No SYCL GPU device is available. "
                             "CPU execution was not substituted for GPU.\n";
                return 1;
            }
#endif
            const auto observations = sycluca::SignalGenerator::generate(
                array, config, 0x5A7CULL);
            const auto result = sycluca::runGpuPipeline(
                array, config, observations);
            std::cout << "[GPU] " << result.status << "\n";
            std::cout << "[GPU] Bartlett azimuth: "
                      << result.bartlett.estimated_azimuth << " degrees\n";
            std::cout << "[GPU] MVDR azimuth: "
                      << result.mvdr.estimated_azimuth << " degrees\n";
            std::cout << "[GPU] Covariance kernel: "
                      << result.covariance_kernel_ms << " ms\n"
                      << "[GPU] Bartlett kernel: "
                      << result.bartlett_kernel_ms << " ms\n"
                      << "[GPU] MVDR kernel: "
                      << result.mvdr_kernel_ms << " ms\n"
                      << "[GPU] Host-to-device transfer: "
                      << result.h2d_ms << " ms\n"
                      << "[GPU] Device-to-host transfer: "
                      << result.d2h_ms << " ms\n"
                      << "[GPU] Complete GPU pipeline: "
                      << result.pipeline_ms << " ms\n";
            return 0;
        }

        throw std::invalid_argument("--mode must be cpu, gpu, or benchmark");
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] " << error.what() << "\n";
        std::cerr << "Usage: sycl_uca --mode cpu|gpu|benchmark "
                     "[--algorithm covariance|bartlett|music|pipeline] "
                     "[--sensors-per-ring 72] [--sensors all]\n";
        return 2;
    }
}
