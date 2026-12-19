#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <chrono>
#include <cstdlib>
#include <omp.h>
#include "../include/validation.h"
#include "../include/matrix_io.h"

using namespace std;

int main(int argc, char* argv[])
{
    bool validate = true;
    for (int i = 1; i < argc; ++i)
        if (string(argv[i]) == "--no-validate") validate = false;

    int N = 4;
    int threads = 4;

    if (argc > 1 && string(argv[1]) != "--no-validate" &&
        !parsePositiveInt(argv[1], N))
    {
        cerr << "Error: matrix size must be a positive integer.\n"
             << "Usage: openmp.exe [N] [threads] [--no-validate]\n";
        return 1;
    }

    if (argc > 2 && string(argv[2]) != "--no-validate" &&
        !parsePositiveInt(argv[2], threads))
    {
        cerr << "Error: thread count must be a positive integer.\n"
             << "Usage: openmp.exe [N] [threads] [--no-validate]\n";
        return 1;
    }

    vector<double> A(static_cast<size_t>(N) * N);
    vector<double> B(A.size());
    vector<double> C(A.size(), 0);

    // Initialize matrices
    srand(42);

    for (size_t i = 0; i < A.size(); i++)
    {
        A[i] = rand() % 10;
        B[i] = rand() % 10;
    }

    // Configure OpenMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    int actualThreads = 1;

    auto start = chrono::steady_clock::now();

    // Parallel matrix multiplication
    #pragma omp parallel
    {
        #pragma omp single
        {
            actualThreads = omp_get_num_threads();
        }

        #pragma omp for schedule(static)
        for (int i = 0; i < N; i++)
        {
            for (int j = 0; j < N; j++)
            {
                for (int k = 0; k < N; k++)
                {
                    C[static_cast<size_t>(i) * N + j] +=
                        A[static_cast<size_t>(i) * N + k] *
                        B[static_cast<size_t>(k) * N + j];
                }
            }
        }
    }

    auto end = chrono::steady_clock::now();

    double time = chrono::duration<double>(end - start).count();

    double checksum = 0;

    for (double value : C)
        checksum += value;

    cout << "OpenMP Matrix Multiplication\n";
    cout << "Matrix Size: " << N << " x " << N << endl;
    cout << "Threads: " << actualThreads << endl;
    cout << setprecision(12);
    cout << "Execution Time: " << time << " seconds\n";
    cout << "Communication Time: 0 seconds\n";
    cout << "Checksum: " << checksum << endl;

    // Exit code 2 signals a failed correctness validation
    int exitCode = 0;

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

    return exitCode;
}