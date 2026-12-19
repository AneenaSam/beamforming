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
- **Arrival timing:** Hover over any sensor in the array plot to see its exact physical arrival delay, ring, and arrival rank. The dashboard also reports minimum and maximum delay per ring; per-sensor values are exported in `data/sensor_delays.csv`.
- **Processing time:** The dashboard displays signal generation, covariance, Bartlett, and MVDR processing times for each run, plus total processing and end-to-end run time. Measurements are exported in `data/processing_times.csv`.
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
   - Overlaid Bartlett and MVDR spatial spectra scan $0^\circ \to 360^\circ$. Labeled vertical markers show the incoming signal angle and the Bartlett/MVDR estimated angles in degrees.
   - MVDR (minimum variance distortionless response) computes $P(\theta)=1/(a^H R^{-1}a)$ using a diagonally loaded covariance matrix for numerical stability.
   - Spectra are saved as `data/beam_power.csv` and `data/mvdr_power.csv`.
3. **Oscilloscope (Phase Difference):**
   - Live time-domain waveforms comparing the first sensor captured vs the last sensor captured across the $1.029\text{ m}$ circular aperture.

## SYCL Build

With `BEAMFORMING_ENABLE_SYCL=ON`, per-sensor delay calculation, received-signal synthesis, covariance estimation, and Bartlett/MVDR angle scans run in SYCL 2020 kernels. MVDR covariance Cholesky factorization remains on the host. The default `run.bat` build uses the standard C++ CPU path. For Intel oneAPI DPC++, use:

```cmd
cmake -S . -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx -DBEAMFORMING_ENABLE_SYCL=ON
cmake --build build-sycl
set BEAMFORMING_EXECUTABLE=build-sycl\beamforming_app.exe
python visualization\animated_wavefronts.py
```

For AdaptiveCpp, enable `BEAMFORMING_USE_ADAPTIVECPP`, set `AdaptiveCpp_DIR` to its CMake package directory, and choose a backend with `ACPP_TARGETS` (for example `cuda:sm_89` for an NVIDIA RTX 4050). AdaptiveCpp must be installed with that backend enabled. The dashboard's per-sensor hover tooltip shows the physical arrival delay.

To run the dashboard with a launcher such as WSL, set `BEAMFORMING_COMMAND` to a JSON array containing the launcher and its fixed arguments. The dashboard appends the selected `--sensors` and `--rings` arguments to that command. If unset, it continues to use `BEAMFORMING_EXECUTABLE` (or the default executable path).

On the configured Windows/WSL setup, run `run_gpu_dashboard.bat` to open the dashboard with the AdaptiveCpp CUDA executable. Its generated CSVs and preview image are isolated under `.gpu-dashboard/`, leaving the tracked `data/` and `docs/` files untouched.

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
│   ├── sycl_processing.hpp     # SYCL signal, covariance, and Bartlett interfaces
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
│   ├── sycl_processing.cpp     # Optional SYCL signal, covariance, and Bartlett kernels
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
