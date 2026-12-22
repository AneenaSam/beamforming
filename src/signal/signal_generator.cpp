#include "signal_generator.hpp"
#include <cmath>
#include <random>
#include <stdexcept>

namespace sycluca {

ComplexMatrix SignalGenerator::generate(const SensorArray& array,
                                        const Configuration& config,
                                        std::uint64_t seed) {
    const std::size_t M = array.sensors().size();
    const std::size_t N = config.snapshot_count;
    if (M == 0 || N == 0) {
        throw std::invalid_argument("Signal generation requires sensors and snapshots");
    }

    const double azimuth = config.source_azimuth_deg * 3.14159265358979323846 / 180.0;
    const double elevation = config.source_elevation_deg * 3.14159265358979323846 / 180.0;
    const double ux = std::cos(elevation) * std::cos(azimuth);
    const double uy = std::cos(elevation) * std::sin(azimuth);
    const double uz = std::sin(elevation);
    const double wavelength = config.speed_of_sound / config.signal_frequency;
    const double k = 2.0 * 3.14159265358979323846 / wavelength;

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> noise(0.0f, 1.0f);
    const float signal_power = 1.0f;
    const float noise_power = signal_power
        / std::pow(10.0f, static_cast<float>(config.snr_db / 10.0));
    const float noise_std = std::sqrt(noise_power);

    ComplexMatrix observations(M, std::vector<Complex>(N));
    for (std::size_t sensor = 0; sensor < M; ++sensor) {
        const Sensor& position = array.sensors()[sensor];
        const double projection = position.x * ux + position.y * uy + position.z * uz;
        const double phase = k * projection;
        for (std::size_t snapshot = 0; snapshot < N; ++snapshot) {
            const double time = static_cast<double>(snapshot) / config.sampling_frequency;
            const double tone = 2.0 * 3.14159265358979323846
                              * config.signal_frequency * time;
            const float real = signal_power * std::cos(tone + phase);
            const float imag = signal_power * std::sin(tone + phase);
            observations[sensor][snapshot] = Complex(
                real + noise_std * noise(rng),
                imag + noise_std * noise(rng));
        }
    }
    return observations;
}

}
