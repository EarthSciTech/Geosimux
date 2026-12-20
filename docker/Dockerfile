# Geosimux development/CI image on the official DOLFINx 0.11.0 image.
#
#   docker build -f docker/Dockerfile -t geosimux:0.1.0 .
#   docker run --rm -it -v "$PWD":/work -w /work geosimux:0.1.0 geosimux-check-env --strict
#
# The base image provides DOLFINx 0.11.0, Basix 0.11, FFCx 0.11, UFL 2026.1, PETSc/petsc4py
# and MPI. Geosimux needs the real float64 PETSc build; `geosimux-check-env` verifies it. Record the digest
# you used (`docker images --digests dolfinx/dolfinx`) in the run manifest or the lock file;
# tags can be re-pushed.
FROM dolfinx/dolfinx:v0.11.0

# PIP_BREAK_SYSTEM_PACKAGES is harmless where the image's Python is a virtual environment and
# required where it is the system interpreter; `python3 -m pip` targets whichever is on PATH.
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1

# Shared libraries the PyPI gmsh wheel needs at import time (GUI toolkits are not used).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libglu1-mesa libxcursor1 libxft2 libxinerama1 libxrender1 libfontconfig1 git \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install "gmsh==4.15.2"

WORKDIR /opt/geosimux
COPY pyproject.toml README.md ./
COPY src ./src
RUN python3 -m pip install --editable ".[test,lint]"

WORKDIR /work
CMD ["geosimux-check-env"]
