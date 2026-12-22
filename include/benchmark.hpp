#pragma once

#include "configuration.hpp"
#include "sensor_array.hpp"
#include <string>

namespace sycluca {

struct BenchmarkRow {
    std::string timestamp;
    std::size_t ring_count = 0;
    std::size_t sensors_per_ring = 0;
    std::size_t total_sensors = 0;
    std::string algorithm;
    double cpu_time_ms = 0.0;
    double gpu_kernel_time_ms = 0.0;
    double gpu_pipeline_time_ms = 0.0;
    double cpu_end_to_end_ms = 0.0;
    double gpu_end_to_end_ms = 0.0;
    double host_to_device_ms = 0.0;
    double device_to_host_ms = 0.0;
    double gpu_speedup = 0.0;
    double cpu_doa = 0.0;
    double gpu_doa = 0.0;
    double doa_error = 0.0;
    bool numerical_valid = false;
};

int runBenchmark(const Configuration& base,
                 const std::string& sensor_option,
                 const std::string& csv_path,
                 const std::string& summary_path);

}
