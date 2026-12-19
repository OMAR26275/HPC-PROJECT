#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <mpi.h>
#include "../include/validation.h"
#include "../include/matrix_io.h"

using namespace std;

// Multiply local blocks and accumulate the result
void multiplyBlocks(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int blockSize)
{
    for (int i = 0; i < blockSize; i++)
    {
        for (int j = 0; j < blockSize; j++)
        {
            for (int k = 0; k < blockSize; k++)
            {
                C[i * blockSize + j] +=
                    A[i * blockSize + k] *
                    B[k * blockSize + j];
            }
        }
    }
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    bool validate = true;
    for (int i = 1; i < argc; ++i)
        if (string(argv[i]) == "--no-validate") validate = false;

    int N = 4;

    if (argc > 1 && string(argv[1]) != "--no-validate" &&
        !parsePositiveInt(argv[1], N))
    {
        if (rank == 0)
        {
            cerr << "Error: matrix size must be a positive integer.\n"
                 << "Usage: mpiexec -n <p> cannon.exe [N] [--no-validate]\n";
        }

        MPI_Finalize();
        return 1;
    }

    // Round to the nearest integer to avoid floating-point truncation
    int q = static_cast<int>(lround(sqrt(static_cast<double>(size))));

    // Validate process count
    if (q * q != size)
    {
        if (rank == 0)
        {
            cerr << "Error: process count (" << size
                 << ") must be a perfect square (1, 4, 9, 16, ...).\n";
        }

        MPI_Finalize();
        return 1;
    }

    // Validate matrix size
    if (N % q != 0)
    {
        if (rank == 0)
        {
            cerr << "Error: matrix size " << N
                 << " is not divisible by the process grid dimension ("
                 << q << ").\n";
        }

        MPI_Finalize();
        return 1;
    }

    int blockSize = N / q;
    int blockElements = blockSize * blockSize;

    // Create a periodic 2D Cartesian grid
    int dims[2] = {q, q};
    int periods[2] = {1, 1};

    MPI_Comm grid;

    MPI_Cart_create(
        MPI_COMM_WORLD,
        2,
        dims,
        periods,
        0,
        &grid
    );

    int coords[2];

    MPI_Cart_coords(grid, rank, 2, coords);

    int row = coords[0];
    int col = coords[1];

    // Global matrices
    vector<double> A, B, C;

    vector<double> packedA;
    vector<double> packedB;
    vector<double> packedC;

    // Local matrices
    vector<double> localA(blockElements);
    vector<double> localB(blockElements);
    vector<double> localC(blockElements, 0);

    if (rank == 0)
    {
        A.resize(static_cast<size_t>(N) * N);
        B.resize(A.size());
        C.resize(A.size());

        packedA.resize(A.size());
        packedB.resize(A.size());
        packedC.resize(A.size());

        // Same input as previous implementations
        srand(42);

        for (size_t i = 0; i < A.size(); i++)
        {
            A[i] = rand() % 10;
            B[i] = rand() % 10;
        }
    }

    MPI_Barrier(grid);

    double communicationTime = 0.0;
    double start = MPI_Wtime();

    // Pack matrices into contiguous blocks
    if (rank == 0)
    {
        for (int p = 0; p < size; p++)
        {
            int position[2];

            MPI_Cart_coords(grid, p, 2, position);

            int blockRow = position[0];
            int blockCol = position[1];

            for (int i = 0; i < blockSize; i++)
            {
                for (int j = 0; j < blockSize; j++)
                {
                    int globalRow = blockRow * blockSize + i;
                    int globalCol = blockCol * blockSize + j;

                    size_t globalIndex =
                        static_cast<size_t>(globalRow) * N
                        + globalCol;

                    size_t packedIndex =
                        static_cast<size_t>(p) * blockElements
                        + i * blockSize + j;

                    packedA[packedIndex] = A[globalIndex];
                    packedB[packedIndex] = B[globalIndex];
                }
            }
        }
    }

    // Distribute blocks of A and B
    {
        double commStart = MPI_Wtime();
        MPI_Scatter(
            packedA.data(), blockElements, MPI_DOUBLE,
            localA.data(), blockElements, MPI_DOUBLE,
            0, grid
        );
        communicationTime += MPI_Wtime() - commStart;
    }

    {
        double commStart = MPI_Wtime();
        MPI_Scatter(
            packedB.data(), blockElements, MPI_DOUBLE,
            localB.data(), blockElements, MPI_DOUBLE,
            0, grid
        );
        communicationTime += MPI_Wtime() - commStart;
    }

    int source, destination;

    // Initial skewing of A: shift left by row
    if (row != 0)
    {
        MPI_Cart_shift(
            grid, 1, -row,
            &source, &destination
        );

        {
            double commStart = MPI_Wtime();
            MPI_Sendrecv_replace(
                localA.data(),
                blockElements,
                MPI_DOUBLE,
                destination, 0,
                source, 0,
                grid,
                MPI_STATUS_IGNORE
            );
            communicationTime += MPI_Wtime() - commStart;
        }
    }

    // Initial skewing of B: shift up by column
    if (col != 0)
    {
        MPI_Cart_shift(
            grid, 0, -col,
            &source, &destination
        );

        {
            double commStart = MPI_Wtime();
            MPI_Sendrecv_replace(
                localB.data(),
                blockElements,
                MPI_DOUBLE,
                destination, 1,
                source, 1,
                grid,
                MPI_STATUS_IGNORE
            );
            communicationTime += MPI_Wtime() - commStart;
        }
    }

    // Find neighboring processes
    int left, right, up, down;

    MPI_Cart_shift(grid, 1, -1, &right, &left);
    MPI_Cart_shift(grid, 0, -1, &down, &up);

    // Cannon's main algorithm
    for (int step = 0; step < q; step++)
    {
        multiplyBlocks(
            localA,
            localB,
            localC,
            blockSize
        );

        // No shift needed after the final multiplication
        if (step < q - 1)
        {
            // Shift A left
            {
                double commStart = MPI_Wtime();
                MPI_Sendrecv_replace(
                    localA.data(),
                    blockElements,
                    MPI_DOUBLE,
                    left, 2,
                    right, 2,
                    grid,
                    MPI_STATUS_IGNORE
                );
                communicationTime += MPI_Wtime() - commStart;
            }

            // Shift B up
            {
                double commStart = MPI_Wtime();
                MPI_Sendrecv_replace(
                    localB.data(),
                    blockElements,
                    MPI_DOUBLE,
                    up, 3,
                    down, 3,
                    grid,
                    MPI_STATUS_IGNORE
                );
                communicationTime += MPI_Wtime() - commStart;
            }
        }
    }

    // Gather the result blocks
    {
        double commStart = MPI_Wtime();
        MPI_Gather(
            localC.data(),
            blockElements,
            MPI_DOUBLE,
            packedC.data(),
            blockElements,
            MPI_DOUBLE,
            0,
            grid
        );
        communicationTime += MPI_Wtime() - commStart;
    }

    // Reconstruct the global result matrix
    if (rank == 0)
    {
        for (int p = 0; p < size; p++)
        {
            int position[2];

            MPI_Cart_coords(grid, p, 2, position);

            for (int i = 0; i < blockSize; i++)
            {
                for (int j = 0; j < blockSize; j++)
                {
                    int globalRow =
                        position[0] * blockSize + i;

                    int globalCol =
                        position[1] * blockSize + j;

                    C[static_cast<size_t>(globalRow) * N
                      + globalCol] =
                        packedC[
                            static_cast<size_t>(p) * blockElements
                            + i * blockSize + j
                        ];
                }
            }
        }
    }

    double localTime = MPI_Wtime() - start;
    double executionTime = 0;

    MPI_Reduce(
        &localTime,
        &executionTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        grid
    );

    double maxCommunicationTime = 0.0;
    MPI_Reduce(&communicationTime, &maxCommunicationTime, 1,
               MPI_DOUBLE, MPI_MAX, 0, grid);

    // Exit code 2 signals a failed correctness validation (root process)
    int exitCode = 0;

    // Display results
    if (rank == 0)
    {
        double checksum = 0;

        for (double value : C)
            checksum += value;

        cout << "Cannon's Matrix Multiplication\n";
        cout << "Matrix Size: " << N << " x " << N << endl;
        cout << "Processes: " << size << endl;
        cout << "Process Grid: " << q << " x " << q << endl;
        cout << "Block Size: " << blockSize
             << " x " << blockSize << endl;

        cout << setprecision(12);
        cout << "Execution Time: "
             << executionTime << " seconds\n";

        cout << "Communication Time: " << maxCommunicationTime << " seconds\n";
        cout << "Checksum: " << checksum << endl;

        if (validate)
        {
            vector<double> reference = sequentialReference(A, B, N);

            if (!validateResult(reference, C))
                exitCode = 2;
        }

        if (N <= 4)
        {
            printMatrix("Input Matrix A", A, N);
            printMatrix("Input Matrix B", B, N);
            printMatrix("Result Matrix C", C, N);
        }
    }

    MPI_Comm_free(&grid);
    MPI_Finalize();

    return exitCode;
}