$ErrorActionPreference = "Stop"

# Run from the repository root regardless of the current directory
Set-Location (Join-Path $PSScriptRoot "..")

$matrixSizes = @(144, 288, 576, 1152)
$workers = @(1, 4, 9, 16)
$repetitions = 3

$results = @()

# Create results directory
New-Item -ItemType Directory -Force -Path "results" | Out-Null

# Check that all executables exist
$executables = @(
    ".\build\sequential.exe",
    ".\build\openmp.exe",
    ".\build\mpi_basic.exe",
    ".\build\cannon.exe",
    ".\build\cannon_optimized.exe"
)

foreach ($exe in $executables) {
    if (!(Test-Path $exe)) {
        throw "Missing executable: $exe"
    }
}

# Benchmark function
function Invoke-Benchmark {
    param(
        [string]$Algorithm,
        [int]$N,
        [int]$Workers,
        [int]$Run
    )

    Write-Host "Running $Algorithm | N=$N | Workers=$Workers | Run=$Run" -ForegroundColor Cyan

    switch ($Algorithm) {

        "Sequential" {
            $output = & ".\build\sequential.exe" $N
        }

        "OpenMP" {
            $output = & ".\build\openmp.exe" $N $Workers --no-validate
        }

        "Basic MPI" {
            $output = & mpiexec -n $Workers ".\build\mpi_basic.exe" $N --no-validate
        }

        "Cannon" {
            $output = & mpiexec -n $Workers ".\build\cannon.exe" $N --no-validate
        }

        "Optimized Cannon" {
            $output = & mpiexec -n $Workers ".\build\cannon_optimized.exe" $N --no-validate
        }
    }

    # Check execution status
    if ($LASTEXITCODE -ne 0) {
        throw "Execution failed: $Algorithm | N=$N | Workers=$Workers"
    }

    $outputText = $output -join "`n"

    # Support decimal and scientific notation
    $numberPattern = '([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)'

    # Extract execution time
    $timeMatch = [regex]::Match(
        $outputText,
        "Execution Time:\s*$numberPattern"
    )

    # Extract communication time
    $commMatch = [regex]::Match(
        $outputText,
        "Communication Time:\s*$numberPattern"
    )

    # Extract checksum
    $checksumMatch = [regex]::Match(
        $outputText,
        "Checksum:\s*$numberPattern"
    )

    # Validate extracted results
    if (!$timeMatch.Success -or !$checksumMatch.Success) {
        Write-Host $outputText
        throw "Could not extract results: $Algorithm"
    }

    $executionTime = [double]$timeMatch.Groups[1].Value
    $communicationTime = $null

    if ($commMatch.Success) {
        $communicationTime = [double]$commMatch.Groups[1].Value
    }

    $checksum = [double]$checksumMatch.Groups[1].Value

    # Return benchmark result
    return [PSCustomObject]@{
        Algorithm         = $Algorithm
        MatrixSize        = $N
        Workers           = $Workers
        Run               = $Run
        ExecutionTime     = $executionTime
        CommunicationTime = $communicationTime
        Checksum          = $checksum
    }
}

# Start benchmarking
Write-Host "`n========================================" -ForegroundColor Green
Write-Host "     HPC CANNON PROJECT BENCHMARK" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green

foreach ($N in $matrixSizes) {

    Write-Host "`n===== Matrix Size: $N =====" -ForegroundColor Yellow

    # Sequential benchmark (its checksum is the reference for this size)
    $referenceChecksum = $null

    for ($r = 1; $r -le $repetitions; $r++) {

        $result = Invoke-Benchmark "Sequential" $N 1 $r

        if ($null -eq $referenceChecksum) {
            $referenceChecksum = $result.Checksum
        }
        elseif ($result.Checksum -ne $referenceChecksum) {
            throw "Sequential checksum changed between runs: N=$N"
        }

        $results += $result

        $results | Export-Csv `
            "results\benchmark_raw.csv" `
            -NoTypeInformation
    }

    # Parallel benchmarks
    foreach ($p in $workers) {

        foreach ($algorithm in @(
            "OpenMP",
            "Basic MPI",
            "Cannon",
            "Optimized Cannon"
        )) {

            for ($r = 1; $r -le $repetitions; $r++) {

                $result = Invoke-Benchmark $algorithm $N $p $r

                # Validation is disabled during timing, so compare checksums instead
                if ($result.Checksum -ne $referenceChecksum) {
                    throw "Checksum mismatch: $algorithm | N=$N | Workers=$p | got $($result.Checksum), expected $referenceChecksum"
                }

                $results += $result

                # Save results after every execution
                $results | Export-Csv `
                    "results\benchmark_raw.csv" `
                    -NoTypeInformation
            }
        }
    }
}

# Export final results
$results | Export-Csv `
    "results\benchmark_raw.csv" `
    -NoTypeInformation

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "Benchmark completed successfully!" -ForegroundColor Green
Write-Host "Total executions: $($results.Count)" -ForegroundColor Green
Write-Host "Results saved to results\benchmark_raw.csv" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green