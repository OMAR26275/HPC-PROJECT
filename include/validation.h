#ifndef VALIDATION_H
#define VALIDATION_H
#include <iostream>
#include <vector>
#include <cmath>
inline std::vector<double> sequentialReference(const std::vector<double>& A, const std::vector<double>& B, int N) {
    std::vector<double> C(static_cast<size_t>(N)*N, 0.0);
    for(int i=0;i<N;++i) for(int j=0;j<N;++j) for(int k=0;k<N;++k)
        C[static_cast<size_t>(i)*N+j] += A[static_cast<size_t>(i)*N+k]*B[static_cast<size_t>(k)*N+j];
    return C;
}
inline bool validateResult(const std::vector<double>& reference, const std::vector<double>& result) {
    if(reference.size()!=result.size()) { std::cout << "Validation: FAILED - Size mismatch\n"; return false; }
    size_t mismatches=0; double maxError=0;
    for(size_t i=0;i<reference.size();++i) {
        double error=std::abs(reference[i]-result[i]);
        if(!std::isfinite(error)) { ++mismatches; continue; }
        if(error>maxError) maxError=error;
        if(error>1e-8) ++mismatches;
    }
    std::cout << "\n===== Correctness Validation =====\nElements Checked: " << reference.size()
              << "\nMismatched Elements: " << mismatches << "\nMaximum Finite Error: " << maxError
              << "\nValidation: " << (mismatches==0 ? "PASSED" : "FAILED") << '\n';
    return mismatches==0;
}
#endif
