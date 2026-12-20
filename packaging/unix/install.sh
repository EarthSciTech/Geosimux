#!/usr/bin/env bash
# Installs Geosimux with its full finite element stack (FEniCSx, PETSc, MPI, Gmsh) into this
# folder: a private conda-forge environment in ./env, created with micromamba (downloaded
# into ./.micromamba). Nothing is installed elsewhere; delete the folder to uninstall.
#
#   bash install.sh
#   ./geosimux-run geosimux-check-env --strict
set -euo pipefail
cd "$(dirname "$0")"
here="$(pwd)"
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) plat=linux-64 ;;
  Linux-aarch64) plat=linux-aarch64 ;;
  Darwin-x86_64) plat=osx-64 ;;
  Darwin-arm64) plat=osx-arm64 ;;
  *) echo "unsupported system: $(uname -s) $(uname -m)"; exit 1 ;;
esac
export MAMBA_ROOT_PREFIX="$here/.micromamba"
mm="$MAMBA_ROOT_PREFIX/bin/micromamba"
if [ ! -x "$mm" ]; then
  echo "downloading micromamba ($plat)"
  mkdir -p "$MAMBA_ROOT_PREFIX"
  curl -fsSL "https://micro.mamba.pm/api/micromamba/$plat/latest" | tar -xj -C "$MAMBA_ROOT_PREFIX" bin/micromamba
fi
echo "creating the environment in $here/env (a few minutes)"
"$mm" create -y -q -p "$here/env" -f packaging/unix/environment-runtime.yml
"$here/env/bin/python" -m pip install -q --no-deps --no-build-isolation --editable "$here"
echo
echo "Geosimux installed. Check it with:"
echo "  ./geosimux-run geosimux-check-env --strict"
