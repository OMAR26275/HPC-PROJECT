from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GRAPHS = ROOT / "graphs"

GRAPHS.mkdir(exist_ok=True)

# Load benchmark results
df = pd.read_csv(RESULTS / "benchmark_corrected.csv")

# Calculate average performance
summary = df.groupby(
    ["Algorithm", "MatrixSize", "Workers"],
    as_index=False
).agg(
    ExecutionTime=("ExecutionTime", "mean"),
    CommunicationTime=("CommunicationTime", "mean"),
    StdDev=("ExecutionTime", "std")
)

# Sequential baseline for each matrix size
baseline = summary[
    summary["Algorithm"] == "Sequential"
].set_index("MatrixSize")["ExecutionTime"]

summary["SequentialTime"] = summary["MatrixSize"].map(baseline)

summary["Speedup"] = (
    summary["SequentialTime"] / summary["ExecutionTime"]
)

summary["Efficiency"] = (
    summary["Speedup"] / summary["Workers"] * 100
)

summary["CommunicationOverhead"] = (
    summary["CommunicationTime"] /
    summary["ExecutionTime"] * 100
)

# Export per-configuration summary table
summary_table = summary.rename(columns={
    "ExecutionTime": "MeanTime",
    "StdDev": "StdTime",
    "CommunicationTime": "MeanCommunication",
    "Efficiency": "EfficiencyPercent",
    "CommunicationOverhead": "CommunicationPercent"
})[[
    "MatrixSize", "Algorithm", "Workers", "MeanTime", "StdTime",
    "MeanCommunication", "Speedup", "EfficiencyPercent", "CommunicationPercent"
]].sort_values(["MatrixSize", "Algorithm", "Workers"])

summary_table.to_csv(RESULTS / "benchmark_summary.csv", index=False)
print("Generated: benchmark_summary.csv")

algorithms = [
    "OpenMP",
    "Basic MPI",
    "Cannon",
    "Optimized Cannon"
]

mpi_algorithms = [
    "Basic MPI",
    "Cannon",
    "Optimized Cannon"
]

largest_size = summary["MatrixSize"].max()
largest_workers = summary["Workers"].max()

plt.rcParams.update({
    "font.size": 11,
    "figure.figsize": (10, 6)
})


def save_graph(filename):
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(GRAPHS / filename, dpi=300)
    plt.close()

    print(f"Generated: {filename}")


# =====================================
# Graph 1: Execution Time vs Matrix Size
# =====================================

plt.figure()

for algorithm in ["Sequential"] + algorithms:

    workers = 1 if algorithm == "Sequential" else largest_workers

    data = summary[
        (summary["Algorithm"] == algorithm) &
        (summary["Workers"] == workers)
    ].sort_values("MatrixSize")

    plt.plot(
        data["MatrixSize"],
        data["ExecutionTime"],
        marker="o",
        label=algorithm
    )

plt.title(f"Execution Time vs Matrix Size ({largest_workers} Parallel Workers)")
plt.xlabel("Matrix Size (N)")
plt.ylabel("Execution Time (seconds)")
plt.legend()

save_graph("01_execution_time_vs_matrix_size.png")


# =====================================
# Graph 2: Execution Time vs Workers
# =====================================

plt.figure()

for algorithm in algorithms:

    data = summary[
        (summary["Algorithm"] == algorithm) &
        (summary["MatrixSize"] == largest_size)
    ].sort_values("Workers")

    plt.plot(
        data["Workers"],
        data["ExecutionTime"],
        marker="o",
        label=algorithm
    )

plt.axhline(
    baseline.loc[largest_size],
    linestyle="--",
    label="Sequential Baseline"
)

plt.title(f"Execution Time vs Workers (N={largest_size})")
plt.xlabel("Number of Workers")
plt.ylabel("Execution Time (seconds)")
plt.xticks([1, 4, 9, 16])
plt.legend()

save_graph("02_execution_time_vs_workers.png")


# =====================================
# Graph 3: Speedup
# =====================================

plt.figure()

for algorithm in algorithms:

    data = summary[
        (summary["Algorithm"] == algorithm) &
        (summary["MatrixSize"] == largest_size)
    ].sort_values("Workers")

    plt.plot(
        data["Workers"],
        data["Speedup"],
        marker="o",
        label=algorithm
    )

plt.plot(
    [1, 4, 9, 16],
    [1, 4, 9, 16],
    linestyle="--",
    label="Ideal Speedup"
)

plt.title(f"Speedup vs Workers (N={largest_size})")
plt.xlabel("Number of Workers")
plt.ylabel("Speedup")
plt.xticks([1, 4, 9, 16])
plt.legend()

save_graph("03_speedup.png")


# =====================================
# Graph 4: Parallel Efficiency
# =====================================

plt.figure()

for algorithm in algorithms:

    data = summary[
        (summary["Algorithm"] == algorithm) &
        (summary["MatrixSize"] == largest_size)
    ].sort_values("Workers")

    plt.plot(
        data["Workers"],
        data["Efficiency"],
        marker="o",
        label=algorithm
    )

plt.axhline(
    100,
    linestyle="--",
    label="Ideal Efficiency"
)

plt.title(f"Parallel Efficiency (N={largest_size})")
plt.xlabel("Number of Workers")
plt.ylabel("Efficiency (%)")
plt.xticks([1, 4, 9, 16])
plt.legend()

save_graph("04_parallel_efficiency.png")


# =====================================
# Graph 5: Communication Time
# =====================================

plt.figure()

for algorithm in mpi_algorithms:

    data = summary[
        (summary["Algorithm"] == algorithm) &
        (summary["MatrixSize"] == largest_size)
    ].sort_values("Workers")

    plt.plot(
        data["Workers"],
        data["CommunicationTime"],
        marker="o",
        label=algorithm
    )

plt.title(f"MPI Communication Time (N={largest_size})")
plt.xlabel("Number of Processes")
plt.ylabel("Communication Time (seconds)")
plt.xticks([1, 4, 9, 16])
plt.legend()

save_graph("05_communication_time.png")


# =====================================
# Graph 6: Communication Overhead
# =====================================

plt.figure()

for algorithm in mpi_algorithms:

    data = summary[
        (summary["Algorithm"] == algorithm) &
        (summary["MatrixSize"] == largest_size)
    ].sort_values("Workers")

    plt.plot(
        data["Workers"],
        data["CommunicationOverhead"],
        marker="o",
        label=algorithm
    )

plt.title(f"Exposed Communication Overhead (N={largest_size})")
plt.xlabel("Number of Processes")
plt.ylabel("Communication Overhead (%)")
plt.xticks([1, 4, 9, 16])
plt.legend()

save_graph("06_communication_overhead.png")


# =====================================
# Graph 7: Cannon Optimization
# =====================================

comparison = summary.pivot(
    index=["MatrixSize", "Workers"],
    columns="Algorithm",
    values="ExecutionTime"
).reset_index()

comparison["Improvement"] = (
    (comparison["Cannon"] -
     comparison["Optimized Cannon"]) /
    comparison["Cannon"] * 100
)

comparison.rename(columns={"Improvement": "ImprovementPercent"})[[
    "MatrixSize", "Workers", "ImprovementPercent"
]].dropna().sort_values(["MatrixSize", "Workers"]).to_csv(
    RESULTS / "cannon_comparison.csv", index=False
)
print("Generated: cannon_comparison.csv")

plt.figure()

for size in sorted(comparison["MatrixSize"].unique()):

    data = comparison[
        comparison["MatrixSize"] == size
    ].sort_values("Workers")

    plt.plot(
        data["Workers"],
        data["Improvement"],
        marker="o",
        label=f"N={size}"
    )

plt.axhline(0, linestyle="--")

plt.title("Optimized Cannon vs Original Cannon")
plt.xlabel("Number of Processes")
plt.ylabel("Performance Improvement (%)")
plt.xticks([1, 4, 9, 16])
plt.legend()

save_graph("07_cannon_optimization.png")

print("\nAll seven graphs generated successfully!")
print(f"Graphs directory: {GRAPHS}")