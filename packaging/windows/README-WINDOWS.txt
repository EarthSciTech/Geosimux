Geosimux __VERSION__ for Windows
=================================

The finite element part of Geosimux (FEniCSx, PETSc, MPI) does not run natively on Windows,
so the Windows package runs the ready-made Geosimux image in Docker Desktop.

1. Install Docker Desktop (https://www.docker.com/products/docker-desktop/) and start it.
2. Double-click check-installation.cmd. The first run downloads the image (a few GB).
3. Open a Command Prompt in this folder and run, for example:

       geosimux.cmd bash cases/porous_viscoplastic_cylinder/runs/01_smoke.sh
       geosimux.cmd                      (a Linux shell with Geosimux ready)

   Results appear in the "results" folder here.

This folder also holds the complete Geosimux repository (code, cases, configs, data, docs) to
read, and geosimux-__VERSION__-py3-none-any.whl, the pure-Python core
(pip install geosimux-__VERSION__-py3-none-any.whl; no finite element layer).

Alternative without Docker: install Ubuntu under WSL2 (wsl --install -d Ubuntu-24.04) and use
the Linux package there.

Start with README.md and cases/README.md. Licence: MIT (LICENSE).
