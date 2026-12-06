# Configure C++ Compiler
& "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation

# Configure Microsoft MPI
$env:Path += ";C:\Program Files\Microsoft MPI\Bin"

$env:MSMPI_INC = "C:\Program Files (x86)\Microsoft SDKs\MPI\Include"

$env:MSMPI_LIB64 = "C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64"

Write-Host "Environment is ready!" -ForegroundColor Green