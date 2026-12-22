param(
    [switch]$PortableAvx2,
    [switch]$RunBench,
    [switch]$Pgo,
    [switch]$Lto
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

# Locate g++ / clang++
$Compiler = $null
foreach ($cand in @("g++", "clang++")) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd) { $Compiler = $cmd.Source; break }
}

if (-not $Compiler) {
    $fallback = @(
        "C:\msys64\ucrt64\bin\g++.exe",
        "C:\msys64\mingw64\bin\g++.exe",
        "C:\w64devkit\bin\g++.exe",
        "C:\Users\$env:USERNAME\.gemini\antigravity\brain\da33ec4d-20c1-4784-a155-bd982ffebbd1\scratch\w64devkit\bin\g++.exe"
    )
    foreach ($p in $fallback) {
        if (Test-Path $p) { $Compiler = $p; break }
    }
}

if (-not $Compiler) {
    throw "No C++20 compiler found (g++ / clang++). Install MSYS2 UCRT64 or w64devkit and add bin/ to PATH."
}

$ArchFlags = if ($PortableAvx2) {
    @("-mavx2", "-mfma", "-mbmi", "-mbmi2", "-mpopcnt")
} else {
    @("-march=native")
}

$Srcs = @(
    "src\main.cpp",
    "src\bitboard.cpp",
    "src\board.cpp",
    "src\movegen.cpp",
    "src\nnue.cpp",
    "src\search.cpp",
    "src\uci.cpp"
)

$BaseFlags = @("-O3", "-std=c++20") + $ArchFlags + @("-pthread", "-static", "-Wall", "-Wextra")
if ($Lto) {
    $BaseFlags += @("-flto=auto")
}

if ($Pgo) {
    $ProfDir = Join-Path $env:TEMP ("obsidian_pgo_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $ProfDir | Out-Null
    try {
        $GenFlags = $BaseFlags + @("-fprofile-generate=$ProfDir")
        Write-Host "Building PGO instrumentation binary with $Compiler ($($ArchFlags -join ' '))..."
        & $Compiler @GenFlags @Srcs -o "obsidian.exe"
        if ($LASTEXITCODE -ne 0) { throw "PGO generate build failed with exit code $LASTEXITCODE" }

        Write-Host "Collecting PGO profile..."
        & ".\obsidian.exe" bench | Out-Null
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = (Join-Path $Root "obsidian.exe")
        $psi.WorkingDirectory = $Root
        $psi.RedirectStandardInput = $true
        $psi.RedirectStandardOutput = $true
        $psi.UseShellExecute = $false
        $proc = [System.Diagnostics.Process]::Start($psi)
        foreach ($item in @(
            @{ pos = "position startpos"; go = "go depth 13" },
            @{ pos = "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"; go = "go depth 12" },
            @{ pos = "position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"; go = "go depth 14" }
        )) {
            $proc.StandardInput.WriteLine($item.pos)
            $proc.StandardInput.WriteLine($item.go)
            $proc.StandardInput.Flush()
            while ($null -ne ($ln = $proc.StandardOutput.ReadLine())) {
                if ($ln.StartsWith("bestmove")) { break }
            }
        }
        $proc.StandardInput.WriteLine("position startpos")
        $proc.StandardInput.WriteLine("go perft 5")
        $proc.StandardInput.WriteLine("quit")
        $proc.StandardInput.Flush()
        $proc.WaitForExit()

        $UseFlags = $BaseFlags + @("-fprofile-use=$ProfDir", "-fprofile-correction")
        Write-Host "Building PGO-optimized obsidian.exe..."
        & $Compiler @UseFlags @Srcs -o "obsidian.exe"
        if ($LASTEXITCODE -ne 0) { throw "PGO use build failed with exit code $LASTEXITCODE" }
    } finally {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $ProfDir
    }
} else {
    Write-Host "Building obsidian.exe with $Compiler ($($ArchFlags -join ' '))..."
    & $Compiler @BaseFlags @Srcs -o "obsidian.exe"
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed with exit code $LASTEXITCODE" }
}

Write-Host "Build succeeded: $Root\obsidian.exe"
if ($RunBench) {
    & ".\obsidian.exe" bench
}
