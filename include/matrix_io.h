#ifndef MATRIX_IO_H
#define MATRIX_IO_H

#include <iostream>
#include <vector>
#include <cerrno>
#include <climits>
#include <cstdlib>

// Parse a strictly positive integer. Rejects empty text, trailing characters
// (for example "12abc"), zero, negative values, and values that overflow int.
inline bool parsePositiveInt(const char* text, int& value)
{
    if (text == nullptr || *text == '\0')
        return false;

    char* end = nullptr;
    errno = 0;
    long parsed = std::strtol(text, &end, 10);

    if (errno != 0 || *end != '\0' || parsed <= 0 || parsed > INT_MAX)
        return false;

    value = static_cast<int>(parsed);
    return true;
}

// Print an N x N row-major matrix (used to demonstrate input and output for small N).
inline void printMatrix(const char* title, const std::vector<double>& M, int N)
{
    std::cout << "\n" << title << ":\n";

    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
            std::cout << M[static_cast<size_t>(i) * N + j] << "\t";

        std::cout << "\n";
    }
}

#endif
