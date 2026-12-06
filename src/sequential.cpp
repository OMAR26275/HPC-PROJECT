#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include <chrono>
#include <cstdlib>

using namespace std;

int main(int argc, char* argv[])
{
    int N = 4;

    if (argc > 1 && string(argv[1]) != "--no-validate")
        N = atoi(argv[1]);

    if (N <= 0)
        return 1;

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

    auto start = chrono::steady_clock::now();

    // Sequential matrix multiplication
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

    auto end = chrono::steady_clock::now();

    double time = chrono::duration<double>(end - start).count();

    double checksum = 0;

    for (double value : C)
        checksum += value;

    cout << "Sequential Matrix Multiplication\n";
    cout << "Matrix Size: " << N << " x " << N << endl;
    cout << setprecision(12);
    cout << "Execution Time: " << time << " seconds\n";
    cout << "Communication Time: 0 seconds\n";
    cout << "Checksum: " << checksum << endl;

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

    return 0;
}