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

// Local block multiplication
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
                 << "Usage: mpiexec -n <p> cannon_optimized.exe [N] [--no-validate]\n";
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

    // Create 2D Cartesian grid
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

    // Current local blocks
    vector<double> localA(blockElements);
    vector<double> localB(blockElements);
    vector<double> localC(blockElements, 0);

    // Incoming blocks for double buffering
    vector<double> nextA(blockElements);
    vector<double> nextB(blockElements);

    // Separate send buffers
    vector<double> sendA(blockElements);
    vector<double> sendB(blockElements);

    // Initialize global matrices
    if (rank == 0)
    {
        A.resize(static_cast<size_t>(N) * N);
        B.resize(A.size());
        C.resize(A.size());

        packedA.resize(A.size());
        packedB.resize(A.size());
        packedC.resize(A.size());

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

    // Pack matrices into blocks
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

    // Distribute matrix blocks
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

    // Initial skewing of A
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

    // Initial skewing of B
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

    // Identify neighbors
    int left, right, up, down;

    MPI_Cart_shift(grid, 1, -1, &right, &left);
    MPI_Cart_shift(grid, 0, -1, &down, &up);

    // Optimized Cannon's Algorithm
    for (int step = 0; step < q; step++)
    {
        MPI_Request requests[4];

        if (step < q - 1)
        {
            // Prepare separate send buffers
            for (int i = 0; i < blockElements; i++)
            {
                sendA[i] = localA[i];
                sendB[i] = localB[i];
            }

            // Start receiving next A block
            {
                double commStart = MPI_Wtime();
                MPI_Irecv(
                    nextA.data(),
                    blockElements,
                    MPI_DOUBLE,
                    right, 2,
                    grid,
                    &requests[0]
                );
                communicationTime += MPI_Wtime() - commStart;
            }

            // Start receiving next B block
            {
                double commStart = MPI_Wtime();
                MPI_Irecv(
                    nextB.data(),
                    blockElements,
                    MPI_DOUBLE,
                    down, 3,
                    grid,
                    &requests[1]
                );
                communicationTime += MPI_Wtime() - commStart;
            }

            // Start sending A to the left
            {
                double commStart = MPI_Wtime();
                MPI_Isend(
                    sendA.data(),
                    blockElements,
                    MPI_DOUBLE,
                    left, 2,
                    grid,
                    &requests[2]
                );
                communicationTime += MPI_Wtime() - commStart;
            }

            // Start sending B upwards
            {
                double commStart = MPI_Wtime();
                MPI_Isend(
                    sendB.data(),
                    blockElements,
                    MPI_DOUBLE,
                    up, 3,
                    grid,
                    &requests[3]
                );
                communicationTime += MPI_Wtime() - commStart;
            }
        }

        // Compute while communication is in progress
        multiplyBlocks(
            localA,
            localB,
            localC,
            blockSize
        );

        if (step < q - 1)
        {
            // Wait for communication completion
            {
                double commStart = MPI_Wtime();
                MPI_Waitall(
                    4,
                    requests,
                    MPI_STATUSES_IGNORE
                );
                communicationTime += MPI_Wtime() - commStart;
            }

            // Switch to the newly received blocks
            localA.swap(nextA);
            localB.swap(nextB);
        }
    }

    // Gather result blocks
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

    // Reconstruct result matrix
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

        cout << "Optimized Cannon's Matrix Multiplication\n";
        cout << "Matrix Size: " << N << " x " << N << endl;
        cout << "Processes: " << size << endl;
        cout << "Process Grid: " << q << " x " << q << endl;

        cout << "Block Size: " << blockSize
             << " x " << blockSize << endl;

        cout << "Communication: Non-blocking\n";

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