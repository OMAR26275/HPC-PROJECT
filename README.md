# Cannon's Algorithm — HPC Project

## Project Overview

This project investigates parallel matrix multiplication using shared-memory and distributed-memory programming techniques. It implements and evaluates Cannon's algorithm alongside sequential, OpenMP, and basic MPI implementations.

An optimized version of Cannon's algorithm is also implemented using non-blocking MPI communication and double buffering to investigate the benefits of overlapping communication with computation.

## Implementations

1. Sequential Matrix Multiplication
2. OpenMP Matrix Multiplication
3. Basic MPI Matrix Multiplication
4. Original Cannon's Algorithm
5. Optimized Cannon's Algorithm

## Project Objectives

- Implement and compare five matrix multiplication approaches.
- Support dynamic matrix sizes and worker counts.
- Validate parallel results against sequential multiplication.
- Measure execution time and communication overhead.
- Calculate speedup and parallel efficiency.
- Evaluate strong scalability.
- Investigate non-blocking communication optimization.

## Technologies

- C++
- OpenMP
- Microsoft MPI
- PowerShell
- Python for offline performance visualization
- Visual Studio Code
- Microsoft Visual C++ Compiler

## Project Structure

```text
Cannon-HPC-Project/
├── build/
├── graphs/
├── include/
│   └── validation.h
├── report/
├── results/
├── scripts/
│   ├── benchmark.ps1
│   ├── benchmark_optimized.ps1
│   └── plot_results.py
├── src/
│   ├── sequential.cpp
│   ├── openmp.cpp
│   ├── mpi_basic.cpp
│   ├── cannon.cpp
│   └── cannon_optimized.cpp
├── tests/
├── README.md
└── setup.ps1
```

## Environment Setup

Initialize the development environment using PowerShell:

```powershell
. .\setup.ps1
```

## Running the Implementations

### Sequential

```powershell
.\build\sequential.exe 512
```

### OpenMP

```powershell
.\build\openmp.exe 512 4
```

### Basic MPI

```powershell
mpiexec -n 4 .\build\mpi_basic.exe 512
```

### Original Cannon

```powershell
mpiexec -n 4 .\build\cannon.exe 512
```

### Optimized Cannon

```powershell
mpiexec -n 4 .\build\cannon_optimized.exe 512
```

## Configuration Requirements

Cannon's algorithm requires a perfect-square number of MPI processes and a matrix dimension divisible by the process grid dimension.

Basic MPI requires a matrix dimension divisible by the number of processes.

## Correctness Validation

Parallel implementations are validated by comparing every output matrix element against a sequential reference result.

Validation can be disabled during performance benchmarking using the `--no-validate` argument.

## Automated Benchmarking

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\benchmark.ps1
```

The experimental configuration includes:

- Matrix sizes: 144, 288, 576, and 1152.
- Worker counts: 1, 4, 9, and 16.
- Three repetitions per configuration.
- 204 measurements in the final benchmark dataset.

## Performance Visualization

```powershell
python .\scripts\plot_results.py
```

The generated graphs include execution time, speedup, parallel efficiency, communication time, communication overhead, and optimization improvement.

## Experimental Results

For a matrix size of 1152 using 16 workers:

| Implementation | Execution Time (s) | Speedup |
|---|---:|---:|
| Sequential | 1.578258 | 1.00 |
| OpenMP | 0.236684 | 6.67 |
| Basic MPI | 0.310382 | 5.08 |
| Cannon | 0.092464 | 17.07 |
| Optimized Cannon | 0.093666 | 16.85 |

## Conclusion

Cannon's algorithm demonstrated strong scalability and substantially reduced execution time compared with sequential matrix multiplication in the tested configurations.

The non-blocking optimization improved performance in several configurations, with a maximum observed improvement of 19.78%. However, its effectiveness depended on matrix size, process count, communication progress, and additional buffering overhead.

The results demonstrate the importance of experimentally evaluating parallel optimization techniques rather than assuming that non-blocking communication always improves performance.

## Experimental Limitations

Each configuration was measured three times. Original and corrected optimized Cannon measurements were collected in separate benchmark sessions. Communication timing represents exposed MPI overhead rather than pure network transfer time. Small performance differences should therefore be interpreted cautiously.