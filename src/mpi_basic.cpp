#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <cstdlib>
#include <mpi.h>
#include "../include/validation.h"

using namespace std;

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

    if (argc > 1 && string(argv[1]) != "--no-validate")
        N = atoi(argv[1]);

    // Validate matrix size
    if (N <= 0 || N % size != 0)
    {
        if (rank == 0)
        {
            cout << "Matrix size must be positive and "
                 << "divisible by the number of processes.\n";
        }

        MPI_Finalize();
        return 1;
    }

    int localRows = N / size;

    vector<double> A;
    vector<double> B(static_cast<size_t>(N) * N);
    vector<double> C;

    vector<double> localA(static_cast<size_t>(localRows) * N);
    vector<double> localC(localA.size(), 0);

    // Initialize matrices on the root process
    if (rank == 0)
    {
        A.resize(B.size());
        C.resize(B.size());

        srand(42);

        for (size_t i = 0; i < A.size(); i++)
        {
            A[i] = rand() % 10;
            B[i] = rand() % 10;
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double communicationTime = 0.0;
    double start = MPI_Wtime();

    // Distribute rows of matrix A
    {
        double commStart = MPI_Wtime();
        MPI_Scatter(
            A.data(),
            localRows * N,
            MPI_DOUBLE,
            localA.data(),
            localRows * N,
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD
        );
        communicationTime += MPI_Wtime() - commStart;
    }

    // Send matrix B to all processes
    {
        double commStart = MPI_Wtime();
        MPI_Bcast(
            B.data(),
            N * N,
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD
        );
        communicationTime += MPI_Wtime() - commStart;
    }

    // Local matrix multiplication
    for (int i = 0; i < localRows; i++)
    {
        for (int j = 0; j < N; j++)
        {
            for (int k = 0; k < N; k++)
            {
                localC[static_cast<size_t>(i) * N + j] +=
                    localA[static_cast<size_t>(i) * N + k] *
                    B[static_cast<size_t>(k) * N + j];
            }
        }
    }

    // Collect results on the root process
    {
        double commStart = MPI_Wtime();
        MPI_Gather(
            localC.data(),
            localRows * N,
            MPI_DOUBLE,
            C.data(),
            localRows * N,
            MPI_DOUBLE,
            0,
            MPI_COMM_WORLD
        );
        communicationTime += MPI_Wtime() - commStart;
    }

    double localTime = MPI_Wtime() - start;
    double executionTime = 0;

    // Get maximum execution time
    MPI_Reduce(
        &localTime,
        &executionTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    double maxCommunicationTime = 0.0;
    MPI_Reduce(&communicationTime, &maxCommunicationTime, 1,
               MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    // Display results
    if (rank == 0)
    {
        double checksum = 0;

        for (double value : C)
            checksum += value;

        cout << "Basic MPI Matrix Multiplication\n";
        cout << "Matrix Size: " << N << " x " << N << endl;
        cout << "Processes: " << size << endl;
        cout << setprecision(12);
        cout << "Execution Time: " << executionTime << " seconds\n";
        cout << "Communication Time: " << maxCommunicationTime << " seconds\n";
        cout << "Checksum: " << checksum << endl;

        if (validate)

        {

            vector<double> reference = sequentialReference(A, B, N);

            validateResult(reference, C);

        }
        
        if (N <= 4)
        {
            cout << "\nResult Matrix:\n";

            for (int i = 0; i < N; i++)
            {
                for (int j = 0; j < N; j++)
                    cout << C[static_cast<size_t>(i) * N + j] << "\t";

                cout << endl;
            }
        }
    }

    MPI_Finalize();

    return 0;
}