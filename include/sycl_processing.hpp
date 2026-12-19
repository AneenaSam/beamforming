#pragma once

#include "circular_array.hpp"
#include <vector>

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
    std::vector<double>& waveforms);

void computeCovarianceSYCL(
    const std::vector<std::vector<double>>& snapshots_real,
    const std::vector<std::vector<double>>& snapshots_imag,
    std::vector<std::vector<double>>& covariance_real,
    std::vector<std::vector<double>>& covariance_imag);

void computeBartlettSpectrumSYCL(
    const std::vector<Sensor>& sensors,
    const std::vector<std::vector<double>>& covariance_real,
    const std::vector<std::vector<double>>& covariance_imag,
    const std::vector<double>& scan_angles_deg,
    double wavenumber,
    std::vector<double>& powers);

} // namespace beamforming
