#!/usr/bin/env bash
# Source build of the pinned FEniCSx 0.11 stack WITHOUT Docker, conda or Fortran.
#
# This records the build that produced the first FEniCSx execution of Geosimux
# . It was run on a Linux machine (Ubuntu 24.04, GCC 13,
# Python 3.13, CMake 3.28, Ninja) where GitHub was the only reachable source, so every
# component is fetched from GitHub. It has been run once, on that machine only.
# Prefer docs/INSTALL.md routes A (conda) or B (Docker): they give MUMPS and Gmsh, which
# this build lacks (no Fortran compiler -> SuperLU_dist instead of MUMPS;
# Gmsh sources are not on GitHub).
#
# Usage: PREFIX=/opt/fx BUILD=/tmp/fx-build bash docker/source-build.sh
set -euo pipefail
PREFIX=${PREFIX:-/opt/fx}
BUILD=${BUILD:-/tmp/fx-build}
NP=${NP:-2}
BLAS=${BLAS:-/usr/lib/x86_64-linux-gnu/libblas.so.3}
LAPACK=${LAPACK:-/usr/lib/x86_64-linux-gnu/liblapack.so.3}
PY=${PY:-python3.13}
mkdir -p "$PREFIX" "$BUILD" && cd "$BUILD"
clone() { git clone -q --depth 1 --branch "$2" "https://github.com/$1" "$3"; }

# 1. MPICH (C/C++ only)
curl -sL -o mpich.tgz https://github.com/pmodels/mpich/releases/download/v5.0.1/mpich-5.0.1.tar.gz
tar xzf mpich.tgz && (cd mpich-5.0.1 && ./configure --prefix="$PREFIX" --disable-fortran \
  --disable-doc --with-device=ch3:nemesis && make -j"$NP" && make install)
export PATH="$PREFIX/bin:$PATH"

# 2. Python environment and pure-Python build tools (pip cannot reach PyPI here)
$PY -m venv --system-site-packages "$PREFIX/venv"
export PATH="$PREFIX/venv/bin:$PATH"
SP=$("$PREFIX/venv/bin/python" -c "import site; print(site.getsitepackages()[0])")
mkdir -p "$PREFIX/pylib" && echo "$PREFIX/pylib" > "$SP/fx_pylib.pth"
clone pytest-dev/pluggy 1.6.0 pluggy; clone pytest-dev/iniconfig v2.1.0 iniconfig
clone pytest-dev/pytest 9.0.3 pytest; clone pypa/trove-classifiers 2025.9.11.17 trove
clone pypa/hatch hatchling-v1.27.0 hatch; clone scikit-build/scikit-build-core v0.11.6 skbc
clone cython/cython 3.1.4 cython; clone pypa/setuptools v80.9.0 setuptools
cp -r pluggy/src/pluggy iniconfig/src/iniconfig pytest/src/_pytest pytest/src/pytest \
  trove/src/trove_classifiers hatch/backend/src/hatchling skbc/src/scikit_build_core \
  cython/Cython cython/pyximport cython/cython.py "$PREFIX/pylib/"
printf 'version = __version__ = "1.6.0"\nversion_tuple = (1, 6, 0)\n' > "$PREFIX/pylib/pluggy/_version.py"
printf 'version = __version__ = "2.1.0"\nversion_tuple = (2, 1, 0)\n' > "$PREFIX/pylib/iniconfig/_version.py"
printf 'version = __version__ = "9.0.3"\nversion_tuple = (9, 0, 3)\n' > "$PREFIX/pylib/_pytest/_version.py"
printf 'version = __version__ = "0.11.6"\nversion_tuple = (0, 11, 6)\n' > "$PREFIX/pylib/scikit_build_core/_version.py"
cp -r setuptools/setuptools setuptools/pkg_resources setuptools/_distutils_hack "$SP/"
mkdir -p "$SP/setuptools-80.9.0.dist-info"
printf 'Metadata-Version: 2.1\nName: setuptools\nVersion: 80.9.0\n' > "$SP/setuptools-80.9.0.dist-info/METADATA"
"$PREFIX/venv/bin/python" - "$SP" <<'PYEOF'
import sys, tomllib
eps = tomllib.load(open("setuptools/pyproject.toml", "rb"))["project"]["entry-points"]
lines = []
for group, items in eps.items():
    lines += [f"[{group}]"] + [f"{k} = {v}" for k, v in items.items()] + [""]
open(f"{sys.argv[1]}/setuptools-80.9.0.dist-info/entry_points.txt", "w").write("\n".join(lines))
PYEOF
echo "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; enabled = os.environ.get(var, 'local') == 'local'; enabled and __import__('_distutils_hack').add_shim(); " > "$SP/distutils-precedence.pth"

# 3. Header/library dependencies
curl -sL -o boost.tar.xz https://github.com/boostorg/boost/releases/download/boost-1.89.0/boost-1.89.0-b2-nodocs.tar.xz
tar xJf boost.tar.xz && mkdir -p "$PREFIX/include" && cp -r boost-1.89.0/boost "$PREFIX/include/boost"
clone gabime/spdlog v1.17.0 spdlog; clone zeux/pugixml v1.15 pugixml
for p in spdlog pugixml; do
  cmake -G Ninja -S $p -B $p/build -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON -DSPDLOG_BUILD_SHARED=ON -DSPDLOG_BUILD_EXAMPLE=OFF
  cmake --build $p/build && cmake --install $p/build
done
clone HDFGroup/hdf5 2.1.1 hdf5
CC=mpicc cmake -G Ninja -S hdf5 -B hdf5/build -DCMAKE_INSTALL_PREFIX="$PREFIX" -DCMAKE_BUILD_TYPE=Release \
  -DHDF5_ENABLE_PARALLEL=ON -DHDF5_ENABLE_ZLIB_SUPPORT=ON -DBUILD_TESTING=OFF -DHDF5_BUILD_EXAMPLES=OFF \
  -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_CPP_LIB=OFF -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_JAVA=OFF
ninja -C hdf5/build -j"$NP" && ninja -C hdf5/build install
clone kahip/kahip v3.25 kahip
CC=mpicc CXX=mpicxx cmake -G Ninja -S kahip -B kahip/build -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_BUILD_TYPE=Release -DNONATIVEOPTIMIZATIONS=on
ninja -C kahip/build -j"$NP" && ninja -C kahip/build install

# 4. PETSc + petsc4py (real, double, 32-bit indices, SuperLU_dist; no Fortran)
clone petsc/petsc v3.25.1 "$PREFIX/petsc"
export PETSC_DIR="$PREFIX/petsc" PETSC_ARCH=linux-gnu-real64-32
(cd "$PETSC_DIR" && python ./configure PETSC_ARCH=$PETSC_ARCH --with-cc=mpicc --with-cxx=mpicxx \
  --with-fc=0 --with-debugging=0 --COPTFLAGS=-O2 --CXXOPTFLAGS=-O2 --with-shared-libraries \
  --with-64-bit-indices=no --with-scalar-type=real --with-precision=double \
  --with-blaslapack-lib="[$LAPACK,$BLAS]" --download-superlu_dist --download-superlu \
  --with-x=0 --with-petsc4py=1 && make PETSC_DIR="$PETSC_DIR" PETSC_ARCH=$PETSC_ARCH MAKE_NP="$NP" all)
echo "$PETSC_DIR/$PETSC_ARCH/lib" > "$SP/petsc4py_path.pth"

# 5. mpi4py, nanobind, FEniCS components
clone mpi4py/mpi4py 4.1.1 mpi4py; clone wjakob/nanobind v2.9.2 nanobind
(cd nanobind && git submodule update --init --depth 1)
clone FEniCS/basix v0.11.0 basix; clone FEniCS/ufl 2026.1.0 ufl; clone FEniCS/ffcx v0.11.0 ffcx
clone FEniCS/dolfinx v0.11.0.post0 dolfinx
PIP="pip install --no-build-isolation --no-deps --no-index"
MPICC=mpicc $PIP ./mpi4py
$PIP ./nanobind ./ufl ./ffcx
$PIP -Ccmake.build-type=Release -Ccmake.define.BLAS_LIBRARIES="$BLAS" \
  -Ccmake.define.LAPACK_LIBRARIES="$LAPACK;$BLAS" ./basix
BASIX_DIR=$(python -c "import basix, os; print(os.path.join(os.path.dirname(basix.__file__), 'lib', 'cmake', 'basix'))")
export PKG_CONFIG_PATH="$PETSC_DIR/$PETSC_ARCH/lib/pkgconfig:$PREFIX/lib/pkgconfig"
CC=mpicc CXX=mpicxx cmake -G Ninja -S dolfinx/cpp -B dolfinx/cpp/build -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PREFIX" -DBasix_DIR="$BASIX_DIR" -DHDF5_ROOT="$PREFIX" \
  -DBoost_ROOT="$PREFIX" -DDOLFINX_ENABLE_ADIOS2=OFF -DDOLFINX_ENABLE_PARMETIS=OFF \
  -DDOLFINX_ENABLE_SCOTCH=OFF -DDOLFINX_ENABLE_SLEPC=OFF -DDOLFINX_ENABLE_KAHIP=ON \
  -DDOLFINX_ENABLE_SUPERLU_DIST=OFF -DDOLFINX_ENABLE_PETSC=ON -DPython3_EXECUTABLE="$(command -v python)"
ninja -C dolfinx/cpp/build -j"$NP" && ninja -C dolfinx/cpp/build install
(cd dolfinx/python && CMAKE_PREFIX_PATH="$PREFIX" $PIP -Ccmake.build-type=Release \
  -Ccmake.define.Basix_DIR="$BASIX_DIR" -Ccmake.define.CMAKE_PREFIX_PATH="$PREFIX" .)

cat > "$PREFIX/env.sh" <<EOF2
export PATH=$PREFIX/bin:$PREFIX/venv/bin:\$PATH
export PETSC_DIR=$PETSC_DIR PETSC_ARCH=$PETSC_ARCH
export LD_LIBRARY_PATH=$PREFIX/lib:$PETSC_DIR/$PETSC_ARCH/lib:\${LD_LIBRARY_PATH:-}
EOF2
echo "done: source $PREFIX/env.sh, then pip install --no-build-isolation --no-deps -e . and geosimux-check-env"
