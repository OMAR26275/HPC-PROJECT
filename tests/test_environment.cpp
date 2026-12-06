#include <iostream>
#include <mpi.h>
#include <omp.h>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    std::cout << "MPI Process: " << rank
              << " / " << size
              << " | OpenMP Max Threads: "
              << omp_get_max_threads()
              << std::endl;

    MPI_Finalize();

    return 0;
}