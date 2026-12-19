$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$path = 'results\benchmark_raw.csv'
$old = @(Import-Csv $path)
$keep = @($old | Where-Object { $_.Algorithm -ne 'Optimized Cannon' })
if ($keep.Count -ne 156) { throw 'Expected 156 existing non-optimized measurements.' }
$new = @()
$number = '([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)'
foreach ($n in @(144,288,576,1152)) {
    $expected = @($keep | Where-Object { $_.Algorithm -eq 'Sequential' -and [int]$_.MatrixSize -eq $n } | Select-Object -ExpandProperty Checksum -Unique)
    if ($expected.Count -ne 1) { throw "Inconsistent reference checksum for N=$n" }
    foreach ($p in @(1,4,9,16)) {
        for ($r=1; $r -le 3; $r++) {
            Write-Host "Optimized Cannon | N=$n | Workers=$p | Run=$r"
            $output = & mpiexec -n $p '.\build\cannon_optimized.exe' $n --no-validate
            if ($LASTEXITCODE -ne 0) { throw 'MPI execution failed.' }
            $s = $output -join "`n"
            $t = [regex]::Match($s,"Execution Time:\s*$number")
            $c = [regex]::Match($s,"Communication Time:\s*$number")
            $k = [regex]::Match($s,"Checksum:\s*$number")
            if (!$t.Success -or !$c.Success -or !$k.Success) { throw "Missing metric: $s" }
            if ([double]$k.Groups[1].Value -ne [double]$expected[0]) { throw "Checksum mismatch: $s" }
            if ([double]$t.Groups[1].Value -le 0 -or [double]$c.Groups[1].Value -gt [double]$t.Groups[1].Value) { throw "Invalid timing: $s" }
            $new += [pscustomobject]@{ Algorithm='Optimized Cannon'; MatrixSize=$n; Workers=$p; Run=$r; ExecutionTime=$t.Groups[1].Value; CommunicationTime=$c.Groups[1].Value; Checksum=$k.Groups[1].Value }
            $new | Export-Csv 'results\benchmark_optimized.csv' -NoTypeInformation
        }
    }
}
if ($new.Count -ne 48) { throw 'Incomplete optimized measurements.' }
$keep + $new | Export-Csv 'results\benchmark_corrected.csv' -NoTypeInformation
Write-Host 'Completed 48 runs. Original CSV preserved. Final dataset saved to results\benchmark_corrected.csv.'
