import json
import os
import subprocess
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "sensor_positions.csv"
BENCHMARK_FILES = (
    ROOT / "results" / "bartlett_mvdr_cpu_gpu.csv",
    ROOT / "results" / "benchmark.csv",
)
EXECUTABLE = Path(os.environ.get(
    "SYCL_UCA_EXECUTABLE", str(ROOT / "build" / "sycl_uca.exe")
))
SYCL_UCA_COMMAND = os.environ.get("SYCL_UCA_COMMAND")
SENSOR_OPTIONS = [72, 144, 288, 576, 1152, 2304, 4608]


def load_geometry(sensors_per_ring):
    arguments = [
        "--mode", "geometry",
        "--sensors-per-ring", str(sensors_per_ring),
        "--rings", "7",
    ]
    if SYCL_UCA_COMMAND:
        command = json.loads(SYCL_UCA_COMMAND)
        if not isinstance(command, list) or not command or not all(
            isinstance(part, str) for part in command
        ):
            raise ValueError("SYCL_UCA_COMMAND must be a JSON array of strings.")
        subprocess.run(command + arguments, cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
    elif EXECUTABLE.exists():
        subprocess.run([str(EXECUTABLE), *arguments], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)

    if not DATA.exists():
        return pd.DataFrame()
    return pd.read_csv(DATA, comment="#")


def array_figure(geometry):
    figure = go.Figure()
    if geometry.empty:
        return figure

    for ring_id, ring in geometry.groupby("ring_id"):
        figure.add_trace(go.Scatter3d(
            x=ring["x_m"], y=ring["y_m"], z=ring["z_m"],
            mode="markers",
            marker=dict(size=3, opacity=0.85),
            name=f"Ring {int(ring_id) + 1}",
        ))

    figure.update_layout(
        title="Cylindrical sensor array",
        scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
        height=600,
    )
    return figure


def load_benchmarks():
    rows = []
    for path in BENCHMARK_FILES:
        if not path.exists():
            continue
        try:
            frame = pd.read_csv(path)
        except (OSError, pd.errors.ParserError) as error:
            st.error(f"Could not read benchmark report `{path.name}`: {error}")
            continue

        if {"algorithm", "total_sensors", "cpu_time_ms", "gpu_time_ms"} <= set(frame.columns):
            for _, record in frame.iterrows():
                rings = int(record.get("rings", 7))
                rows.append({
                    "algorithm": str(record["algorithm"]).lower(),
                    "total_sensors": int(record["total_sensors"]),
                    "sensors_per_ring": int(record["total_sensors"]) // rings,
                    "cpu_ms": pd.to_numeric(record["cpu_time_ms"], errors="coerce"),
                    "gpu_ms": pd.to_numeric(record["gpu_time_ms"], errors="coerce"),
                    "cpu_pipeline_ms": pd.to_numeric(
                        record.get("cpu_end_to_end_ms", record["cpu_time_ms"]),
                        errors="coerce",
                    ),
                    "gpu_pipeline_ms": pd.to_numeric(
                        record.get("gpu_end_to_end_ms", record["gpu_time_ms"]),
                        errors="coerce",
                    ),
                    "gpu_status": str(record.get("gpu_status", "")),
                    "source": path.name,
                })
        elif {"algorithm", "total_sensors", "cpu_time_ms",
              "gpu_kernel_time_ms"} <= set(frame.columns):
            for _, record in frame.iterrows():
                rings = int(record.get("ring_count", 7))
                gpu_value = record["gpu_kernel_time_ms"]
                rows.append({
                    "algorithm": str(record["algorithm"]).lower(),
                    "total_sensors": int(record["total_sensors"]),
                    "sensors_per_ring": int(record.get(
                        "sensors_per_ring", int(record["total_sensors"]) // rings)),
                    "cpu_ms": pd.to_numeric(record["cpu_time_ms"], errors="coerce"),
                    "gpu_ms": pd.to_numeric(gpu_value, errors="coerce"),
                    "cpu_pipeline_ms": pd.to_numeric(
                        record.get("cpu_end_to_end_ms", record["cpu_time_ms"]),
                        errors="coerce",
                    ),
                    "gpu_pipeline_ms": pd.to_numeric(
                        record.get("gpu_end_to_end_ms",
                                   record.get("gpu_pipeline_time_ms", gpu_value)),
                        errors="coerce",
                    ),
                    "gpu_status": "",
                    "source": path.name,
                })
    return pd.DataFrame(rows)


st.set_page_config(page_title="SYCL Cylindrical UCA", layout="wide")
st.title("SYCL Cylindrical UCA")

st.subheader("1. Three-dimensional sensor array")
sensors_per_ring = st.selectbox(
    "Sensors per ring",
    [72, 144, 288, 576, 1152, 2304, 4608],
    index=0,
)
geometry = load_geometry(sensors_per_ring)
ring_count = 7
total_sensors = ring_count * sensors_per_ring

st.write(
    f"Rings: **{ring_count}**  |  "
    f"Sensors per ring: **{sensors_per_ring}**  |  "
    f"Total sensors: **{total_sensors}**"
)
st.plotly_chart(array_figure(geometry), width="stretch")

st.subheader("2. CPU vs GPU execution time")
benchmark = load_benchmarks()
algorithm = st.selectbox("Algorithm", ["bartlett", "mvdr"], format_func=str.upper)
benchmark_sensor_count = st.selectbox(
    "Sensors per ring for timing",
    SENSOR_OPTIONS,
    index=SENSOR_OPTIONS.index(sensors_per_ring),
)

if benchmark.empty:
    st.info("Benchmark not yet available for this configuration.")
else:
    row = benchmark[
        (benchmark["sensors_per_ring"] == benchmark_sensor_count)
        & (benchmark["algorithm"] == algorithm)
    ]
    if row.empty:
        st.info("Benchmark not yet available for this configuration.")
    else:
        record = row.iloc[-1]
        cpu_time = float(record["cpu_ms"])
        gpu_time = record["gpu_ms"]

        columns = st.columns(2)
        columns[0].metric("CPU algorithm time", f"{cpu_time:,.3f} ms")
        if pd.notna(gpu_time):
            gpu_time = float(gpu_time)
            columns[1].metric("GPU kernel time", f"{gpu_time:,.3f} ms")
            speedup = cpu_time / gpu_time if gpu_time > 0 else float("nan")
            st.metric("Algorithm-kernel speedup", f"{speedup:.3f}×")
            chart = go.Figure(go.Bar(
                x=["CPU algorithm", "GPU kernel"],
                y=[cpu_time, gpu_time],
                marker_color=["#4477AA", "#66CCEE"],
                text=[f"{cpu_time:,.3f} ms", f"{gpu_time:,.3f} ms"],
                textposition="outside",
            ))
        else:
            columns[1].metric("GPU kernel time", "Unavailable")
            st.info(record["gpu_status"] or
                    "GPU timing is not present in the benchmark report.")
            chart = go.Figure(go.Bar(
                x=["CPU algorithm"],
                y=[cpu_time],
                marker_color=["#4477AA"],
                text=[f"{cpu_time:,.3f} ms"],
                textposition="outside",
            ))

        chart.update_layout(
            title=f"{algorithm.upper()} · {benchmark_sensor_count * 7:,} sensors · 3-run average",
            yaxis_title="Execution time (ms)",
            margin=dict(l=20, r=20, t=55, b=20),
            height=420,
        )
        st.plotly_chart(chart, width="stretch")
        pipeline_row = benchmark[
            (benchmark["sensors_per_ring"] == benchmark_sensor_count)
            & (benchmark["algorithm"] == "pipeline")
        ]
        if not pipeline_row.empty:
            pipeline = pipeline_row.iloc[-1]
            st.markdown("**Complete pipeline (including covariance and transfers)**")
            pipeline_columns = st.columns(3)
            pipeline_columns[0].metric(
                "CPU pipeline time",
                f"{pipeline['cpu_pipeline_ms']:,.3f} ms",
            )
            if pd.notna(pipeline["gpu_pipeline_ms"]):
                full_gpu_time = float(pipeline["gpu_pipeline_ms"])
                pipeline_columns[1].metric(
                    "GPU end-to-end time", f"{full_gpu_time:,.3f} ms"
                )
                full_speedup = (
                    float(pipeline["cpu_pipeline_ms"]) / full_gpu_time
                    if full_gpu_time > 0 else float("nan")
                )
                pipeline_columns[2].metric(
                    "Pipeline speedup", f"{full_speedup:.3f}×"
                )
            else:
                pipeline_columns[1].metric("GPU end-to-end time", "Unavailable")
        st.caption(f"Timing source: {record['source']}.")
