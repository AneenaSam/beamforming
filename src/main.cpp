#include "circular_array.hpp"
#include "signal_generator.hpp"
#include "covariance.hpp"
#include "bartlett.hpp"
#include "mvdr.hpp"
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <random>
#include <string>
#include <stdexcept>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace {

size_t parseSizeArgument(const std::string& value, const std::string& name) {
    if (value.empty() || value.front() == '-') {
        throw std::invalid_argument(name + " must be a positive integer.");
    }
    size_t parsed_chars = 0;
    const unsigned long long parsed = std::stoull(value, &parsed_chars);
    if (parsed_chars != value.size() || parsed == 0
        || parsed > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
        throw std::invalid_argument(name + " must be a positive integer.");
    }
    return static_cast<size_t>(parsed);
}

bool exportProcessingTimes(
    const std::string& backend,
    const std::vector<std::pair<std::string, double>>& timings) {
    std::ofstream file("data/processing_times.csv");
    if (!file.is_open()) {
        return false;
    }

    file << "backend,stage,duration_ms\n";
    for (const auto& timing : timings) {
        file << backend << "," << timing.first << ","
             << std::fixed << std::setprecision(6) << timing.second << "\n";
    }
    file.flush();
    return file.good();
}

}

int main(int argc, char* argv[]) {
    std::cout << "====================================================================\n";
    std::cout << "   CIRCULAR ARRAY BEAMFORMING & DOA ESTIMATION SIMULATION ENGINE   \n";
    std::cout << "====================================================================\n\n";
#ifdef BEAMFORMING_ENABLE_SYCL
    std::cout << "[BACKEND] SYCL enabled for signal processing and beamforming kernels.\n";
#else
    std::cout << "[BACKEND] Standard C++ CPU implementation.\n";
#endif

    // 1. Array Configuration
    beamforming::ArrayConfig config;
    config.speed_of_sound = 343.0;        // m/s
    config.signal_frequency = 1000.0;     // 1 kHz carrier
    config.radius_wavelength_factor = 1.5; // R = 1.5 * lambda = 0.5145 m
    config.num_snapshots = 512;           // N snapshots
    config.snr_db = 20.0;                 // 20 dB SNR
    config.sampling_rate = 8000.0;        // 8 kHz sampling

    bool angle_specified = false;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string argument = argv[i];
            if (argument == "--angle" || argument == "--sensors" || argument == "--rings") {
                if (i + 1 >= argc) {
                    throw std::invalid_argument("Missing value after " + argument + ".");
                }
                const std::string value = argv[++i];
                if (argument == "--angle") {
                    size_t parsed_chars = 0;
                    config.actual_doa_deg = std::stod(value, &parsed_chars);
                    if (parsed_chars != value.size() || !std::isfinite(config.actual_doa_deg)) {
                        throw std::invalid_argument("--angle must be a finite number.");
                    }
                    angle_specified = true;
                } else if (argument == "--sensors") {
                    config.num_sensors = parseSizeArgument(value, "--sensors");
                } else {
                    config.num_rings = parseSizeArgument(value, "--rings");
                }
            } else if (i == 1 && argument.rfind("--", 0) != 0) {
                size_t parsed_chars = 0;
                config.actual_doa_deg = std::stod(argument, &parsed_chars);
                if (parsed_chars != argument.size() || !std::isfinite(config.actual_doa_deg)) {
                    throw std::invalid_argument("The positional angle must be a finite number.");
                }
                angle_specified = true;
            } else {
                throw std::invalid_argument("Unknown argument: " + argument);
            }
        }

        if (config.num_rings > config.num_sensors / 3) {
            throw std::invalid_argument("The sensor total must provide at least three sensors per ring.");
        }
    } catch (const std::exception& error) {
        std::cerr << "[ERROR] " << error.what() << "\n"
                  << "Usage: beamforming_app [angle] [--angle degrees] "
                  << "[--sensors total] [--rings count]\n";
        return 2;
    }

    // Determine Incoming Signal Direction (Random or User-specified)
    if (angle_specified) {
        std::cout << "[CONFIG] Using user-specified incoming signal DOA: "
                  << config.actual_doa_deg << " deg\n";
    } else {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<double> dist(0.0, 360.0);
        config.actual_doa_deg = std::round(dist(gen) * 10.0) / 10.0;
        // True random angle selection across [0.0, 360.0) degrees
        std::cout << ">>> [RANDOM GENERATOR] Selected random incoming signal DOA: " 
                  << std::fixed << std::setprecision(1) << config.actual_doa_deg << " deg <<<\n";
    }

    beamforming::CircularArray array(config);
    array.printSummary(std::cout);

    // Export array geometry
    array.exportToCSV("data/sensor_positions.csv");

    // 2. Incoming Signal Simulation & Propagation
    std::cout << "\n[1/4] Simulating Incoming Planar Wavefront...\n";
    std::cout << "  - Source Azimuth Angle (DOA): " << config.actual_doa_deg << " deg\n";
    std::cout << "  - Carrier Frequency         : " << config.signal_frequency << " Hz\n";
    std::cout << "  - SNR                       : " << config.snr_db << " dB\n";
    std::cout << "  - Number of Snapshots (N)   : " << config.num_snapshots << "\n";

    const auto signal_generation_start = std::chrono::steady_clock::now();
    beamforming::SignalGenerator sig_gen(array, config);
    const double signal_generation_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - signal_generation_start).count();
    sig_gen.exportDelaysToCSV("data/sensor_delays.csv");
    sig_gen.exportWaveformsToCSV("data/received_signals.csv", 256);

    // Display Top 5 Sensors that capture the wave first
    const auto& delays = sig_gen.getSensorDelays();
    std::vector<beamforming::SensorDelayInfo> sorted_delays = delays;
    std::sort(sorted_delays.begin(), sorted_delays.end(), [](const auto& a, const auto& b) {
        return a.arrival_rank < b.arrival_rank;
    });

    std::cout << "\n>>> SENSOR CAPTURE ORDER (Which sensors capture the signal first) <<<\n";
    std::cout << " Rank | Sensor ID | Azimuth (deg) | Time Delay (ms) | Phase Shift (deg) | Status\n";
    std::cout << "------+-----------+---------------+-----------------+-------------------+-------------------\n";
    const auto& sensors = array.getSensors();
    const size_t first_sensor_count = std::min<size_t>(5, sorted_delays.size());
    for (size_t i = 0; i < first_sensor_count; ++i) {
        const auto& d = sorted_delays[i];
        size_t s_id = d.sensor_id;
        std::cout << "  #" << d.arrival_rank << "  | Sensor " << std::setw(2) << s_id << " | "
                  << std::setw(11) << std::fixed << std::setprecision(1) << sensors[s_id].angle_deg << " deg | "
                  << std::setw(11) << std::fixed << std::setprecision(4) << (d.time_delay_s * 1000.0) << " ms | "
                  << std::setw(13) << std::setprecision(2) << d.phase_shift_deg << " deg | FIRST TO CAPTURE\n";
    }
    std::cout << "  ... |    ...    |      ...      |       ...       |        ...        |        ...\n";
    const size_t last_sensor_start = sorted_delays.size() > 2 ? sorted_delays.size() - 2 : 0;
    for (size_t i = last_sensor_start; i < sorted_delays.size(); ++i) {
        const auto& d = sorted_delays[i];
        size_t s_id = d.sensor_id;
        std::cout << " #" << d.arrival_rank << "  | Sensor " << std::setw(2) << s_id << " | "
                  << std::setw(11) << std::fixed << std::setprecision(1) << sensors[s_id].angle_deg << " deg | "
                  << std::setw(11) << std::fixed << std::setprecision(4) << (d.time_delay_s * 1000.0) << " ms | "
                  << std::setw(13) << std::setprecision(2) << d.phase_shift_deg << " deg | LAST TO CAPTURE\n";
    }

    // 3. Covariance Matrix Calculation
    std::cout << "\n[2/4] Computing " << config.num_sensors << " x " << config.num_sensors
              << " Spatial Covariance Matrix Rxx...\n";
    beamforming::CovarianceMatrix cov;
    const auto covariance_start = std::chrono::steady_clock::now();
    cov.compute(sig_gen.getComplexSnapshots());
    const double covariance_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - covariance_start).count();
    cov.exportToCSV("data/covariance_real.csv", "data/covariance_imag.csv");
    std::cout << "  - Matrix Dimension: " << cov.getDimension() << " x " << cov.getDimension() << "\n";
    std::cout << "  - Hermitian Check: " << (cov.verifyHermitian() ? "PASSED [Hermitian]" : "FAILED") << "\n";
    std::cout << "  - Positive Diagonal Check: " << (cov.verifyPositiveDiagonal() ? "PASSED" : "FAILED") << "\n";

    // 4. Bartlett and MVDR beamforming
    std::cout << "\n[3/4] Running Bartlett and MVDR Angular Scans (0 deg to 360 deg)...\n";
    beamforming::BartlettBeamformer beamformer(array);
    const auto bartlett_start = std::chrono::steady_clock::now();
    const auto result = beamformer.scan(cov, 0.0, 360.0, 1.0);
    const double bartlett_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - bartlett_start).count();
    beamforming::BartlettBeamformer::exportToCSV(
        result, config.actual_doa_deg, "data/beam_power.csv");
    beamforming::MVDRBeamformer mvdr_beamformer(array);
    const auto mvdr_start = std::chrono::steady_clock::now();
    const auto mvdr_result = mvdr_beamformer.scan(cov, 0.0, 360.0, 1.0);
    const double mvdr_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - mvdr_start).count();
    if (!beamforming::MVDRBeamformer::exportToCSV(
            mvdr_result, config.actual_doa_deg, "data/mvdr_power.csv")) {
        std::cerr << "[ERROR] Could not write MVDR spectrum to data/mvdr_power.csv\n";
        return 1;
    }

    const std::vector<std::pair<std::string, double>> processing_times = {
        {"signal_generation", signal_generation_ms},
        {"covariance", covariance_ms},
        {"bartlett", bartlett_ms},
        {"mvdr", mvdr_ms},
        {"processing_total", signal_generation_ms + covariance_ms + bartlett_ms + mvdr_ms}
    };
#ifdef BEAMFORMING_ENABLE_SYCL
    const std::string processing_backend = "SYCL";
#else
    const std::string processing_backend = "CPU";
#endif
    if (!exportProcessingTimes(processing_backend, processing_times)) {
        std::cerr << "[ERROR] Could not write processing times to data/processing_times.csv\n";
        return 1;
    }

    std::cout << "\nPROCESSING TIMES (" << processing_backend << ")\n";
    for (const auto& timing : processing_times) {
        std::cout << "  - " << timing.first << ": "
                  << std::fixed << std::setprecision(3) << timing.second << " ms\n";
    }

    // 5. Results & DOA Identification
    double raw_error = std::abs(result.estimated_doa_deg - config.actual_doa_deg);
    double error = std::min(raw_error, 360.0 - raw_error); // Angular distance on circle
    const double mvdr_raw_error = std::abs(mvdr_result.estimated_doa_deg - config.actual_doa_deg);
    const double mvdr_error = std::min(mvdr_raw_error, 360.0 - mvdr_raw_error);
    std::cout << "\n====================================================================\n";
    std::cout << "             DIRECTION OF ARRIVAL (DOA) ESTIMATION RESULTS          \n";
    std::cout << "====================================================================\n";
    std::cout << "  Incoming Signal Direction        : " << std::fixed << std::setprecision(2)
              << config.actual_doa_deg << " deg\n";
    std::cout << "  Bartlett Estimated Direction     : " << result.estimated_doa_deg << " deg\n";
    std::cout << "  Bartlett Angular Error           : " << error << " deg\n";
    std::cout << "  MVDR Estimated Direction         : " << mvdr_result.estimated_doa_deg << " deg\n";
    std::cout << "  MVDR Angular Error               : " << mvdr_error << " deg\n";
    std::cout << "  Peak Beamforming Power           : " << result.max_power_linear << "\n";
    std::cout << "  Bartlett Identification          : "
              << (error <= 1.0 ? "SUCCESS" : "APPROXIMATE") << "\n";
    std::cout << "  MVDR Identification              : "
              << (mvdr_error <= 1.0 ? "SUCCESS" : "APPROXIMATE") << "\n";
    std::cout << "====================================================================\n";

    return 0;
}
