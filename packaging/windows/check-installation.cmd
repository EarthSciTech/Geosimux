@echo off
rem Double-click: downloads the Geosimux image (first time only) and checks the installation.
call "%~dp0geosimux.cmd" geosimux-check-env --strict
pause
