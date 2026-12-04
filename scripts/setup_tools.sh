#!/usr/bin/env bash
# One-time setup, no sudo needed. Uses conda/mamba (miniforge) for everything.
#   - env "ehaa-tools": Octave + C++ deps; builds OpenFace into ./tools/OpenFace
#   - env "ehaa":       the web app (numpy, scikit-learn, fastapi), from environment.yml
#   - COVAREP is cloned into ./tools/covarep and run with Octave
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
source "$(conda info --base)/etc/profile.d/conda.sh"
MAMBA=$(command -v mamba || command -v conda)

# ---------------------------------------------------------------- envs
if ! conda env list | grep -q "^ehaa-tools "; then
  # CPU builds only: on a machine with a GPU conda would otherwise pull ~3 GB of CUDA for OpenCV
  CONDA_OVERRIDE_CUDA="" $MAMBA create -y -n ehaa-tools -c conda-forge octave cmake make compilers "opencv>=4.5" \
    boost-cpp openblas tbb-devel ffmpeg git wget pkg-config
fi
if ! conda env list | grep -q "^ehaa "; then
  $MAMBA env create -y -f environment.yml
fi

conda activate ehaa-tools
mkdir -p tools

# ---------------------------------------------------------------- COVAREP
[ -d tools/covarep ] || git clone --depth 1 https://github.com/covarep/covarep tools/covarep
# Octave packages COVAREP's startup.m loads (signal needs control, tsa needs nan).
# conda's mkoctfile remembers the build-farm compiler paths; point it at this env's compilers.
export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-cc" CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-c++"
export F77="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gfortran"
export FC="$F77"
export DL_LD="$CXX" LD_CXX="$CXX"
octave-cli --no-gui --eval "
  for p = {'control', 'signal', 'nan', 'tsa'}
    if isempty(pkg('list', p{1})), pkg('install', '-forge', p{1}); end
  end"

# ---------------------------------------------------------------- dlib (C++ library; conda's dlib is Python-only)
if [ ! -f tools/dlib/install/lib/cmake/dlib/dlibConfig.cmake ]; then
  mkdir -p tools/dlib
  wget -qO- https://github.com/davisking/dlib/archive/refs/tags/v19.24.6.tar.gz | tar xz -C tools/dlib --strip-components=1
  cmake -S tools/dlib -B tools/dlib/build -D CMAKE_BUILD_TYPE=Release -D CMAKE_INSTALL_PREFIX="$ROOT/tools/dlib/install" \
        -D CMAKE_POSITION_INDEPENDENT_CODE=ON -D DLIB_NO_GUI_SUPPORT=ON -D DLIB_USE_CUDA=OFF
  cmake --build tools/dlib/build -j"$(nproc)" --target install
fi

# ---------------------------------------------------------------- OpenFace
if [ ! -x tools/OpenFace/build/bin/FeatureExtraction ]; then
  [ -d tools/OpenFace ] || git clone --depth 1 https://github.com/TadasBaltrusaitis/OpenFace tools/OpenFace
  pushd tools/OpenFace
  # CEN patch experts (~400 MB)
  [ -s lib/local/LandmarkDetector/model/patch_experts/cen_patches_1.00_of.dat ] || bash download_models.sh
  export OpenBLAS_HOME="$CONDA_PREFIX"
  cmake -S . -B build -D CMAKE_BUILD_TYPE=Release -D CMAKE_PREFIX_PATH="$CONDA_PREFIX;$ROOT/tools/dlib/install" \
        -D CMAKE_INSTALL_RPATH="$CONDA_PREFIX/lib" -D CMAKE_BUILD_WITH_INSTALL_RPATH=ON
  cmake --build build -j"$(nproc)"
  popd
fi

echo
echo "Done. Start the app with:  ./run_app.sh"
