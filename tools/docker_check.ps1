<#
Geosimux: environment check and FEniCSx tests in the pinned Docker image.

Run from PowerShell in the repository root:

    powershell -ExecutionPolicy Bypass -File tools\docker_check.ps1

What it does (all output goes to build\docker_check\, one log per step, plus summary.txt):
  1. records the Docker version;
  2. builds docker/Dockerfile (base image dolfinx/dolfinx:v0.11.0, a multi-GB download the
     first time) and records the base-image digest;
  3. inside the container, with this folder mounted at /work:
       geosimux-check-env --strict
       pytest -m "fenicsx and not slow" -rs           (smoke, mesh, 2D FEM baselines, light 3D)
       geosimux-benchmarks --fem vs benchmarks/results_fem/summary.json
                                                      (all 2D and 3D FEM benchmarks incl. the
                                                       slow ones and the 2-rank MPI check;
                                                       the longest step, up to an hour or more)
       pytest -m "not fenicsx"                        (core suite)
       geosimux-benchmarks vs benchmarks/results/summary.json
       ruff + mypy                                    (the CI lint/type job)
       geosimux-benchmarks --thm vs benchmarks/results_thm/summary.json
                                                      (coupled THM-creep benchmarks B-24 … B-41,
                                                       incl. the 2-rank MPI run; about an hour)
       geosimux-thm on the cube example               (end-to-end 3D coupled run, ParaView output)
       geosimux-benchmarks --frac vs benchmarks/results_frac/summary.json
                                                      (fault/fracture benchmarks F-00 … F-18;
                                                       F-08 is long: about an hour)
       mpirun -n 2 geosimux-benchmarks --frac F-00 F-12 F-13 F-14 F-15
                                                      (parallel interface checks; a 30-min
                                                       timeout turns a stall into exit 124)
       geosimux-thm on Example 5, L1 and L2a caprock, and the comparison script
                                                      (faulted caprock; about an hour per case,
                                                       faster with MUMPS)
Optional: pass -SkipLong to skip steps 11 and 13 (the long fracture runs), or
-Only 04,08,11 to run only the listed steps (00-02, the build, always run).
It changes nothing outside build\docker_check\ and the Docker image cache.
#>
param([switch]$SkipLong, [string[]]$Only)
# "-Only 04,08,11" arrives as one string when the script is started with -File: split it
# PowerShell turns "-Only 04,06" into the numbers 4 and 6: pad back to two digits
if ($Only) { $Only = @($Only | ForEach-Object { "$_" -split "," } | ForEach-Object { "$_".Trim().PadLeft(2, "0") }) }
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$out = Join-Path $root "build\docker_check"
New-Item -ItemType Directory -Force $out | Out-Null
$summary = Join-Path $out "summary.txt"
"Geosimux Docker check, started $(Get-Date -Format o)" | Out-File $summary -Encoding utf8

function Step($name, [scriptblock]$block) {
    $id = $name.Substring(0, 2)
    if ($Only -and ($id -notin @("00", "01", "02")) -and ($id -notin $Only)) {
        "$name skipped" | Out-File $summary -Append -Encoding utf8
        return
    }
    $log = Join-Path $out "$name.log"
    Write-Host "== $name (log: $log)"
    & $block *>&1 | Out-File $log -Encoding utf8
    $code = $LASTEXITCODE
    "$name exit=$code" | Out-File $summary -Append -Encoding utf8
    Write-Host "   exit $code"
}

# Fail fast with a clear message when the Docker engine is not reachable (for example Docker
# Desktop not started yet): otherwise every step "finishes" in seconds with exit code 1.
docker info *> $null
if ($LASTEXITCODE -ne 0) {
    $msg = "Docker engine not reachable. Start Docker Desktop, wait until it reports 'Engine running', then rerun this script."
    $msg | Out-File $summary -Append -Encoding utf8
    Write-Host $msg -ForegroundColor Red
    exit 1
}

$image = "geosimux:dev"; docker image inspect $image *> $null; if ($LASTEXITCODE -ne 0) { $image = "thmcreep:dev" }  # pre-rename image
$inner = "python3 -m pip install -q --no-deps --no-build-isolation --editable . >/dev/null 2>&1 || python3 -m pip install -q --no-deps --editable .;"

Step "00_docker_version" { docker version }
Step "01_build" { docker build -f docker/Dockerfile -t $image . }
Step "02_base_digest" { docker images --digests dolfinx/dolfinx }
Step "03_check_env" { docker run --rm -v "${root}:/work" -w /work $image bash -c "$inner geosimux-check-env --strict" }
Step "04_pytest_fenicsx" { docker run --rm -v "${root}:/work" -w /work $image bash -c "$inner python3 -m pytest -p no:cacheprovider -m 'fenicsx and not slow' -rs" }
Step "05_bench_fem" { docker run --rm --shm-size=1g -v "${root}:/work" -w /work $image bash -c "$inner geosimux-benchmarks --fem --out build/docker_check/bench_fem --baseline benchmarks/results_fem/summary.json" }
Step "06_pytest_core" { docker run --rm -v "${root}:/work" -w /work $image bash -c "$inner python3 -m pytest -p no:cacheprovider -m 'not fenicsx' -q" }
Step "07_bench_point" { docker run --rm -v "${root}:/work" -w /work $image bash -c "$inner geosimux-benchmarks --out build/docker_check/bench_point --baseline benchmarks/results/summary.json" }
Step "08_lint_types" { docker run --rm -v "${root}:/work" -w /work $image bash -c "$inner ruff check src tests examples && ruff format --check src tests examples && mypy src" }
Step "09_bench_thm" { docker run --rm --shm-size=1g -v "${root}:/work" -w /work $image bash -c "$inner geosimux-benchmarks --thm --out build/docker_check/bench_thm --baseline benchmarks/results_thm/summary.json" }
Step "10_example_cube" { docker run --rm -v "${root}:/work" -w /work $image bash -c "$inner geosimux-thm configs/fem3d/cube_continuous_creep.yaml --out build/docker_check/example_cube" }
if (-not $SkipLong) {
    Step "11_bench_frac" { docker run --rm --shm-size=1g -v "${root}:/work" -w /work $image bash -c "$inner geosimux-benchmarks --frac --out build/docker_check/bench_frac --baseline benchmarks/results_frac/summary.json" }
}
Step "12_bench_frac_mpi2" { docker run --rm --shm-size=1g -v "${root}:/work" -w /work $image bash -c "$inner timeout 1800 mpirun -n 2 geosimux-benchmarks --frac --out build/docker_check/bench_frac_mpi2 F-00 F-12 F-13 F-14 F-15" }
if (-not $SkipLong) {
    Step "13_example_faulted" { docker run --rm -v "${root}:/work" -w /work $image bash -c "$inner geosimux-thm configs/fem3d/faulted_caprock_L1.yaml --out build/docker_check/faulted_caprock_L1 --quiet && geosimux-thm configs/fem3d/faulted_caprock_L2a.yaml --out build/docker_check/faulted_caprock_L2a --quiet && python3 -m pip install -q 'matplotlib>=3.8' && python3 examples/fem3d/faulted_caprock_compare.py build/docker_check/faulted_caprock_L1 build/docker_check/faulted_caprock_L2a --out build/docker_check/faulted_caprock_compare" }
}

"finished $(Get-Date -Format o)" | Out-File $summary -Append -Encoding utf8
Write-Host "Done. Results in $out"
Get-Content $summary
if (Select-String -Path $summary -Pattern "exit=[1-9]" -Quiet) {
    Write-Host "At least one step failed: see the logs above." -ForegroundColor Red
    exit 1
}
