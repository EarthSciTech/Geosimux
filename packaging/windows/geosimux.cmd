@echo off
rem Geosimux __VERSION__ for Windows: runs the ready-made Geosimux image in Docker Desktop.
rem   geosimux.cmd                        opens a Linux shell with Geosimux ready
rem   geosimux.cmd geosimux-check-env --strict
rem   geosimux.cmd bash cases/porous_viscoplastic_cylinder/runs/01_smoke.sh
rem Results written to results/ appear in the "results" folder next to this file.
setlocal
set IMAGE=ghcr.io/earthscitech/geosimux:__VERSION__
if /i "%~1"=="--help" goto :help
where docker >nul 2>&1 || (echo Docker Desktop is not installed: https://www.docker.com/products/docker-desktop/ & exit /b 1)
docker info >nul 2>&1 || (echo Docker Desktop is not running: start it and try again. & exit /b 1)
if not exist "%~dp0results" mkdir "%~dp0results"
if "%~1"=="" (
  docker run --rm -it -v "%~dp0results:/opt/geosimux/results" %IMAGE% bash
) else (
  docker run --rm -it -v "%~dp0results:/opt/geosimux/results" %IMAGE% %*
)
exit /b %ERRORLEVEL%
:help
echo Geosimux __VERSION__ for Windows (needs Docker Desktop)
echo   geosimux.cmd                      open a shell with Geosimux ready
echo   geosimux.cmd COMMAND ...          run one command, e.g. geosimux-check-env --strict
echo   results go to: %~dp0results
exit /b 0
