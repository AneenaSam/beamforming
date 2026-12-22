# SYCL Cylindrical UCA Beamforming and DOA Estimation

> **Current implementation:** the CMake target is `sycl_uca`; its CPU path is
> the native C++ implementation. The SYCL GPU path uses device USM for
> covariance, Bartlett, and MVDR calculations and records per-kernel event
> timings separately from transfer and whole-pipeline times. GPU timings only
> appear after running a CUDA-enabled SYCL build on a compatible GPU backend.

## Build and run the SYCL GPU implementation (WSL / AdaptiveCpp)

The RTX 4050 is visible in WSL. This machine uses CUDA Toolkit 12.8 with
AdaptiveCpp; set `ACPP_CUDA_PATH` explicitly because its default was pointing
at CUDA 13.3, which is incompatible with this installed compiler/runtime.

```bash
export ACPP_CUDA_PATH=/usr/local/cuda-12.8
export PATH=/home/aneena/.local/adaptivecpp/bin:/usr/local/cuda-12.8/bin:$PATH
export LD_LIBRARY_PATH=/home/aneena/.local/adaptivecpp/lib:/home/aneena/.local/adaptivecpp/lib64:/home/aneena/llvm-acpp-build/lib:/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export ACPP_TARGETS='cuda:sm_89'
cmake -S /mnt/c/Users/Aneena/OneDrive/Desktop/beamforming \
  -B /home/aneena/beamforming-cuda-implement-build -G Ninja \
  -DCMAKE_CXX_COMPILER=/home/aneena/.local/adaptivecpp/bin/acpp \
  -DBEAMFORMING_ENABLE_SYCL=ON -DBEAMFORMING_USE_ADAPTIVECPP=ON
cmake --build /home/aneena/beamforming-cuda-implement-build --parallel 4
/home/aneena/beamforming-cuda-implement-build/sycl_uca --mode gpu --sensors-per-ring 72
/home/aneena/beamforming-cuda-implement-build/sycl_uca --mode benchmark --sensors 72
```

After building the executable, `run_gpu_dashboard.bat` configures the WSL
command for geometry generation automatically and launches the dashboard.

`results/benchmark.csv` is read by the dashboard. It shows algorithm kernel
time separately from complete pipeline time, which includes covariance and
transfers. The dashboard does not invent GPU timings; before a successful CUDA
benchmark, GPU time stays unavailable. `run_gpu_dashboard.bat` configures the
WSL executable for geometry generation and launches Streamlit.

The rebuilt implementation uses a seven-ring cylindrical array. The initial
configuration contains 72 sensors per ring, or 504 total sensors. Subsequent
sensor-per-ring configurations are 144, 288, 576, 1,152, 2,304, and 4,608,
producing totals of 1,008 through 32,256 sensors.

## Build

```cmd
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="C:/Users/Aneena/AppData/Local/Programs/w64devkit/bin/g++.exe"
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## Run modes

```cmd
build\sycl_uca.exe --mode cpu --sensors-per-ring 72 --rings 7
build\sycl_uca.exe --mode cpu --algorithm music --sensors-per-ring 72
build\sycl_uca.exe --mode gpu --algorithm bartlett --sensors-per-ring 288
build\sycl_uca.exe --mode benchmark --sensors-per-ring 72
build\sycl_uca.exe --mode benchmark --sensors all
```

Native CPU builds do not fabricate GPU benchmark data. GPU modes and benchmarks
require a SYCL-enabled build and an available SYCL GPU device.

The SYCL GPU pipeline uses device USM buffers for observations, covariance,
coordinates, Bartlett spectra, and MVDR workspace. Bartlett and MVDR spectra are
calculated by SYCL work-items on the GPU; final peaks and spectra are copied back
to the host. The current MVDR implementation uses diagonally loaded
conjugate-gradient solves in FP32. MUSIC has no GPU eigenvalue decomposition in
this implementation and is reported separately.

## Dashboard

```cmd
.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

An educational and technical implementation of **Uniform Circular Array (UCA) Beamforming and Direction-of-Arrival (DOA) Estimation** with a configurable cylindrical array, planar wave propagation simulation, and an interactive animated dashboard.

---

## Quick Start (One Command)

In your terminal (Command Prompt or PowerShell) inside this directory, run:

```cmd
run.bat
```

This single command:
1. Compiles the C++ engine using **CMake** and **Ninja**.
2. Runs the automated C++ verification tests.
3. Starts with 72 sensors across seven vertically stacked rings, picks a **random azimuth** $\theta \in [0.0^\circ, 360.0^\circ)$, simulates planar wave propagation, calculates the spatial covariance matrix, and runs Bartlett and MVDR beamforming.
4. Opens the **interactive animated dashboard** with sensor-count and ring-count controls.

---

## Dynamic Random Signal & Interactive Controls

- **Automatic Random Selection:** Every time the simulation runs, a random azimuth angle is chosen using `std::random_device`.
- **Interactive Re-Roll (`R` key or Button):** In the animation window, click **"New Random Signal (R)"** or press the **`R`** key. The application re-simulates the incoming direction, propagation delays, and both beamforming spectra.
- **Pause / Play (`P` key or Button):** Pause wavefront propagation and live cursors.
- **Array size:** Use the dashboard sliders to select 36–360 total sensors and 1–12 vertically stacked rings. The CLI supports larger totals, including 72, 144, 288, 576, 1,152, 2,304, and 4,608 sensors. Any remainder is assigned to the earliest rings.
- **Cylindrical geometry:** Every ring has the same radius and uniform angular spacing within that ring. Ring centers are evenly spaced on the Z axis; `--ring-spacing` configures the vertical distance. The current source/scan is azimuth-only (zero elevation), so Z is exported and visualized but does not change propagation phase.
- **Arrival timing:** Hover over any sensor in the array plot to see its exact physical arrival delay, ring, and arrival rank. The dashboard also reports minimum and maximum delay per ring; per-sensor values are exported in `data/sensor_delays.csv`.
- **Processing time:** The dashboard displays signal generation, covariance, Bartlett, and MVDR processing times for each run, plus total processing and end-to-end run time. Measurements are exported in `data/processing_times.csv`.
- **Manual Override (Optional):** You can also pass any custom angle directly via CLI:
  ```cmd
  build\beamforming_app.exe 135.5
  ```

---

## What the Interactive Animation Displays

1. **Wavefront Propagation & Sensor Capture:**
   - Incoming planar wavefronts moving across space towards the cylindrical sensor array (shown as an XY projection).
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

For AdaptiveCpp, use its `acpp` compiler wrapper and enable `BEAMFORMING_USE_ADAPTIVECPP`; the CMake project uses the wrapper directly without adding the incompatible `-fsycl` flag. Build from WSL and select the needed backends with `ACPP_TARGETS`:

```bash
cmake -S /mnt/c/Users/Aneena/OneDrive/Desktop/beamforming \
  -B /home/aneena/beamforming-acpp-build -G Ninja \
  -DCMAKE_CXX_COMPILER=/home/aneena/.local/adaptivecpp/bin/acpp \
  -DBEAMFORMING_ENABLE_SYCL=ON -DBEAMFORMING_USE_ADAPTIVECPP=ON
ACPP_TARGETS='cuda:sm_89;omp' cmake --build /home/aneena/beamforming-acpp-build
```

Include both `cuda:sm_89` and `omp` to make the explicit GPU and CPU device selectors available to the benchmark. AdaptiveCpp must be built with those backends. The dashboard's per-sensor hover tooltip shows the physical arrival delay.

To run the dashboard with a launcher such as WSL, set `BEAMFORMING_COMMAND` to a JSON array containing the launcher and its fixed arguments. The dashboard appends the selected `--sensors` and `--rings` arguments to that command. If unset, it continues to use `BEAMFORMING_EXECUTABLE` (or the default executable path).

On the configured Windows/WSL setup, run `run_gpu_dashboard.bat` to open the dashboard with the AdaptiveCpp CUDA executable. Its generated CSVs and preview image are isolated under `.gpu-dashboard/`, leaving the tracked `data/` and `docs/` files untouched.

## CPU/GPU Benchmark

The SYCL-enabled executable accepts `--benchmark` to run CPU and GPU device queues against the same seeded signal and seven-ring configurations. It performs a warm-up before collecting repeated timings for covariance, Bartlett, MVDR, and the complete pipeline, then checks numerical consistency and DOA accuracy. The report is written to `results/benchmark.csv`; the output directory is created if needed. Both a SYCL CPU and SYCL GPU device must be available; requesting a GPU benchmark never substitutes a CPU. This compares SYCL implementations on CPU and GPU devices, not the native C++ CPU implementation against SYCL GPU code. MUSIC is not present in this repository and is not included.

```cmd
build-sycl\beamforming_app.exe --benchmark
```

By default this tests all supported totals through 4,608 sensors, with 512 snapshots, a 1-degree scan, and three measured repetitions. Large configurations have quadratic covariance and scan work and can take a long time. A bounded run is:

```cmd
build-sycl\beamforming_app.exe --benchmark --benchmark-max-sensors 288 --snapshots 128 --benchmark-iterations 2 --benchmark-scan-step 5
```

Each CSV row reports one algorithm/configuration with CPU/GPU average, minimum and maximum wall-clock time, GPU speedup, estimated peak USM allocation, estimated host-to-device/device-to-host bytes per run, maximum normalized output error, and validation status. Transfer and memory figures are estimates from the current USM buffers and copies, not hardware counters. Stage timings include allocations, host/device copies, and synchronization; covariance, Bartlett, and MVDR timings exclude signal generation, while pipeline timing includes signal generation, all stages, and synchronization. All timings exclude warm-up. SYCL kernels currently use double precision and copy stage results to host between signal generation, covariance, and scans; reusable USM allocations reduce allocation overhead, while these transfers and serial per-work-item loops remain optimization opportunities. No performance result is assumed: use the CSV generated on the target hardware.

For regular CPU execution, the default configuration is:

```cmd
build\beamforming_app.exe --sensors 72 --rings 7 --ring-spacing 0.1
```

---

## Project Structure

```
├── CMakeLists.txt              # CMake build configuration
├── requirements.txt            # Python dependencies (numpy, matplotlib, scipy)
├── run.bat                     # Single master runner script
├── .gitignore                  # Git ignore rules for build and cache files
├── include/
│   ├── benchmark.hpp           # CPU/GPU SYCL benchmarking interface
│   ├── config.hpp              # Global parameters (sensor total, ring count, c, f, R)
│   ├── circular_array.hpp      # Cylindrical array geometry class
│   ├── sycl_runtime.hpp        # Scoped queues and reusable USM allocations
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
│   ├── benchmark.cpp           # Warmed CPU/GPU device comparison and CSV report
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
