# Circular Array Beamforming and Direction of Arrival (DOA) Estimation

An educational and technical implementation of **Uniform Circular Array (UCA) Beamforming and Direction-of-Arrival (DOA) Estimation** with configurable sensor totals, concentric rings, planar wave propagation simulation, and an interactive animated dashboard.

---

## Quick Start (One Command)

In your terminal (Command Prompt or PowerShell) inside this directory, run:

```cmd
run.bat
```

This single command:
1. Compiles the C++ engine using **CMake** and **Ninja**.
2. Runs the automated C++ verification tests.
3. Starts with 36 sensors on one ring, picks a **random incoming direction** $\theta \in [0.0^\circ, 360.0^\circ)$, simulates planar wave propagation, calculates the spatial covariance matrix, and runs Bartlett and MVDR beamforming.
4. Opens the **interactive animated dashboard** with sensor-count and ring-count controls.

---

## Dynamic Random Signal & Interactive Controls

- **Automatic Random Selection:** Every time the simulation runs, a random azimuth angle is chosen using `std::random_device`.
- **Interactive Re-Roll (`R` key or Button):** In the animation window, click **"New Random Signal (R)"** or press the **`R`** key. The application re-simulates the incoming direction, propagation delays, and both beamforming spectra.
- **Pause / Play (`P` key or Button):** Pause wavefront propagation and live cursors.
- **Array size:** Use the dashboard sliders to select 36–360 total sensors (in increments of 36) and 1–12 concentric rings. Sensors are spread as evenly as possible across rings; ring radii are evenly spaced up to the configured outer radius.
- **Arrival timing:** The dashboard reports the minimum and maximum physical wave arrival delay for each ring. Exact per-sensor delays (seconds and milliseconds), ring IDs, and arrival ranks are exported in `data/sensor_delays.csv`.
- **Manual Override (Optional):** You can also pass any custom angle directly via CLI:
  ```cmd
  build\beamforming_app.exe 135.5
  ```

---

## What the Interactive Animation Displays

1. **Wavefront Propagation & Sensor Capture:**
   - Incoming planar wavefronts moving across space towards the 36-sensor array.
   - Dynamic illumination of sensors as wave crests strike them.
   - Highlights the first and last sensors to capture the wave; their delays depend on the selected source angle, sensor count, and ring layout.
2. **Bartlett and MVDR Beamforming & Peak DOA Detection:**
   - Overlaid Bartlett and MVDR spatial spectra scan $0^\circ \to 360^\circ$ and mark each estimated direction against the true source angle.
   - MVDR (minimum variance distortionless response) computes $P(\theta)=1/(a^H R^{-1}a)$ using a diagonally loaded covariance matrix for numerical stability.
   - Spectra are saved as `data/beam_power.csv` and `data/mvdr_power.csv`.
3. **Oscilloscope (Phase Difference):**
   - Live time-domain waveforms comparing the first sensor captured vs the last sensor captured across the $1.029\text{ m}$ circular aperture.

## SYCL Delay Computation

The project can compute per-sensor planar-wave projections and arrival delays with a SYCL 2020 kernel. The normal `run.bat` build remains compatible with the existing C++ toolchain; enable the SYCL path with an installed Intel oneAPI DPC++ compiler:

```cmd
cmake -S . -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx -DBEAMFORMING_ENABLE_SYCL=ON
cmake --build build-sycl
set BEAMFORMING_EXECUTABLE=build-sycl\beamforming_app.exe
python visualization\animated_wavefronts.py
```

The SYCL option is opt-in because it requires a SYCL compiler/runtime. Without it, the same delay calculation runs on the existing C++ CPU path.

---

## Project Structure

```
├── CMakeLists.txt              # CMake build configuration
├── requirements.txt            # Python dependencies (numpy, matplotlib, scipy)
├── run.bat                     # Single master runner script
├── .gitignore                  # Git ignore rules for build and cache files
├── include/
│   ├── config.hpp              # Global parameters (sensor total, ring count, c, f, R)
│   ├── circular_array.hpp      # Circular array geometry class
│   ├── sycl_delay.hpp          # SYCL delay-kernel interface
│   ├── signal_generator.hpp    # Planar wave propagation & delay synthesizer
│   ├── steering_vector.hpp     # Spatial steering vector calculator
│   ├── beamforming_result.hpp  # Shared spatial-spectrum result
│   ├── covariance.hpp          # M x M spatial covariance matrix calculator
│   ├── bartlett.hpp            # Bartlett beamformer & peak DOA detector
│   └── mvdr.hpp                # MVDR beamformer & peak DOA detector
├── src/
│   ├── circular_array.cpp
│   ├── signal_generator.cpp
│   ├── steering_vector.cpp
│   ├── covariance.cpp
│   ├── bartlett.cpp
│   ├── mvdr.cpp                # Diagonally loaded MVDR spatial spectrum
│   ├── sycl_delay.cpp          # Optional SYCL per-sensor delay kernel
│   └── main.cpp                # Core simulation runner
├── tests/
│   ├── test_geometry.cpp       # Array geometry unit tests
│   └── test_beamformers.cpp    # Bartlett and MVDR spectrum tests
├── visualization/
│   ├── animated_wavefronts.py  # Interactive animated dashboard & oscilloscope
│   └── plot_array.py           # Static dual-pane array geometry plot
├── data/                       # Exported CSV datasets (positions, delays, waveforms, covariance, Bartlett/MVDR spectra)
└── docs/                       # High-resolution animation previews & reports
```
