#!/usr/bin/env bash
# =============================================================================
# One-shot build of CUDA-Q plus the custom sharded MPS backend and persistent
# Hamiltonian-batching backends. Installed ENTIRELY here.
#
# The script carries a compressed, versioned copy of the GPU backend. If
# ./custom_backend is absent after moving the project to another server, it is
# reconstructed locally and then compiled with CUDA-Q. The script creates or
# modifies ./custom_backend, ./cuda-quantum-src, and ./cudaq_local.
# It does not configure or install dependencies for a consuming application.
# Usage (inside a CUDA-Q devdeps container, or a server with a consistent
# clang/gcc<=13 toolchain; your documented cudaq-env provides Python, CUDA,
# cuQuantum, MPI, and the source-build utilities):
#
#     conda activate cudaq-env
#     ./setup_local_cudaq.sh
#
# Everything (CMake, Ninja, LLVM, prerequisites, CUDA-Q, and our backend)
# installs under ./cudaq_local -- nothing touches /usr/local or your home dir.
#
# Knobs (env): CUDAQ_VERSION_TAG / CUDAQ_COMMIT (CUDA-Q source revision),
# CUDAQ_MQPU_TEST_GPUS (GPU list for the package smoke test; default is the
# current CUDA_VISIBLE_DEVICES, then every GPU reported by nvidia-smi),
# CUDAQ_SKIP_GPU_TEST=1, CUDAQ_SETUP_PREFLIGHT_ONLY=1.
# =============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# ---- config -----------------------------------------------------------------
CUDAQ_COMMIT="${CUDAQ_COMMIT:-91ab3092e76dab8887d1fdf0c99a2478ca90581c}"   # == 0.14.2
CUDAQ_VERSION_TAG="${CUDAQ_VERSION_TAG:-0.14.2}"
CUDAQ_REPO="${CUDAQ_REPO:-https://github.com/NVIDIA/cuda-quantum.git}"
CMAKE_BOOTSTRAP_VERSION="${CUDAQ_CMAKE_VERSION:-3.26.4}"
NINJA_BOOTSTRAP_VERSION="${CUDAQ_NINJA_VERSION:-1.11.1}"

LOCAL="$PROJECT_DIR/cudaq_local"          # all installs live here
SRC="$PROJECT_DIR/cuda-quantum-src"       # CUDA-Q source tree
BACKEND="$SRC/runtime/nvqir/cutensornet"  # where our backend files go
PACKAGED_BACKEND="$PROJECT_DIR/custom_backend"
export CUDAQ_TOOLS_INSTALL_PREFIX="$LOCAL"
export XDG_CACHE_HOME="$LOCAL/cache"
export CUDA_CACHE_PATH="$LOCAL/cuda-cache"
mkdir -p "$LOCAL/bin" "$LOCAL/share" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"
export PATH="$LOCAL/bin:$LOCAL/llvm/bin:$PATH"

download_file() { # $1 = URL, $2 = output file
  if command -v curl >/dev/null 2>&1; then
    curl --fail --location --retry 3 --output "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then
    wget --tries=3 --output-document="$2" "$1"
  else
    echo "ERROR: curl or wget is required to download local build tools." >&2
    return 1
  fi
}

bootstrap_local_build_tools() {
  local need_cmake=0 need_ninja=0 bootstrap_dir cmake_installer ninja_tarball
  local installed_cmake installed_ninja
  installed_cmake="$("$LOCAL/bin/cmake" --version 2>/dev/null | awk 'NR == 1 {print $3}' || true)"
  installed_ninja="$("$LOCAL/bin/ninja" --version 2>/dev/null || true)"
  [ "$installed_cmake" = "$CMAKE_BOOTSTRAP_VERSION" ] || need_cmake=1
  [ "$installed_ninja" = "$NINJA_BOOTSTRAP_VERSION" ] || need_ninja=1
  if [ "$need_cmake" = 0 ] && [ "$need_ninja" = 0 ]; then
    echo ">> local build tools: $($LOCAL/bin/cmake --version | head -1); Ninja $($LOCAL/bin/ninja --version)"
    return
  fi

  command -v tar >/dev/null 2>&1 || {
    echo "ERROR: tar is required to bootstrap local CMake/Ninja." >&2
    return 1
  }
  bootstrap_dir="$(mktemp -d "$LOCAL/.tool-bootstrap.XXXXXX")"
  # This directory is generated here and is safe to remove on either success
  # or failure. Quoting through a function avoids a trap with an expanded path.
  cleanup_local_tool_bootstrap() {
    [ -n "${bootstrap_dir:-}" ] && [ -d "$bootstrap_dir" ] &&
      rm -rf -- "$bootstrap_dir"
  }
  trap cleanup_local_tool_bootstrap EXIT

  if [ "$need_cmake" = 1 ]; then
    case "$(uname -s):$(uname -m)" in
      Linux:x86_64|Linux:aarch64)
        cmake_installer="$bootstrap_dir/cmake-install.sh"
        echo ">> installing CMake $CMAKE_BOOTSTRAP_VERSION locally ..."
        download_file \
          "https://github.com/Kitware/CMake/releases/download/v${CMAKE_BOOTSTRAP_VERSION}/cmake-${CMAKE_BOOTSTRAP_VERSION}-linux-$(uname -m).sh" \
          "$cmake_installer"
        bash "$cmake_installer" --skip-license --exclude-subdir --prefix="$LOCAL"
        ;;
      *)
        echo "ERROR: automatic local CMake bootstrap supports Linux x86_64/aarch64;" >&2
        echo "       install CMake and Ninja in $LOCAL/bin on this platform." >&2
        return 1
        ;;
    esac
  fi

  if [ "$need_ninja" = 1 ]; then
    command -v make >/dev/null 2>&1 || {
      echo "ERROR: make is required to build the local Ninja executable." >&2
      return 1
    }
    ninja_tarball="$bootstrap_dir/ninja-${NINJA_BOOTSTRAP_VERSION}.tar.gz"
    echo ">> installing Ninja $NINJA_BOOTSTRAP_VERSION locally ..."
    download_file \
      "https://github.com/ninja-build/ninja/archive/refs/tags/v${NINJA_BOOTSTRAP_VERSION}.tar.gz" \
      "$ninja_tarball"
    tar -xzf "$ninja_tarball" -C "$bootstrap_dir"
    "$LOCAL/bin/cmake" \
      -S "$bootstrap_dir/ninja-${NINJA_BOOTSTRAP_VERSION}" \
      -B "$bootstrap_dir/ninja-build" \
      -G "Unix Makefiles" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS=-static-libstdc++
    "$LOCAL/bin/cmake" --build "$bootstrap_dir/ninja-build" --parallel
    install -m 0755 "$bootstrap_dir/ninja-build/ninja" "$LOCAL/bin/ninja"
  fi

  hash -r
  "$LOCAL/bin/cmake" --version >/dev/null 2>&1 || {
    echo "ERROR: local CMake bootstrap did not produce a working executable." >&2
    return 1
  }
  "$LOCAL/bin/ninja" --version >/dev/null 2>&1 || {
    echo "ERROR: local Ninja bootstrap did not produce a working executable." >&2
    return 1
  }
  echo ">> local build tools: $($LOCAL/bin/cmake --version | head -1); Ninja $($LOCAL/bin/ninja --version)"
  cleanup_local_tool_bootstrap
  trap - EXIT
}

# ---- environment detection: conda (bare metal) vs devdeps container ---------
# Bare-metal mode: conda cudaq-env provides python/cuQuantum, and we build LLVM.
# Container mode  : the devdeps image already has LLVM + cuQuantum + toolchain,
#                   so we skip install_prerequisites and reuse them.
if [ -z "${CONDA_PREFIX:-}" ] || [ "${CONDA_DEFAULT_ENV:-}" = "base" ]; then
  CONDA_EXE="$(command -v conda || true)"
  if [ -z "$CONDA_EXE" ]; then
    for candidate in "$HOME/conda/bin/conda" "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda"; do
      if [ -x "$candidate" ]; then
        CONDA_EXE="$candidate"
        break
      fi
    done
  fi
  if [ -n "$CONDA_EXE" ]; then
    CONDA_BASE="$($CONDA_EXE info --base 2>/dev/null || true)"
    if [ -n "$CONDA_BASE" ] && [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
      source "$CONDA_BASE/etc/profile.d/conda.sh"
      conda activate cudaq-env 2>/dev/null || true
    fi
  fi
fi
command -v git >/dev/null || { echo "ERROR: git required" >&2; exit 1; }
command -v python  >/dev/null 2>&1 || alias python=python3
PY="$(command -v python || command -v python3)"
SITE="$("$PY" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || echo /usr)"

# CUDA-Q's `install_prerequisites.sh -m` intentionally does not install its
# toolchain. Bootstrap the pinned versions ourselves so a fresh checkout never
# depends on CMake/Ninja from another project or on administrator access.
bootstrap_local_build_tools

# Is LLVM already provided (devdeps container)?  Then we're in PREBUILT mode.
PREBUILT=0
for d in "${LLVM_INSTALL_PREFIX:-}" /opt/llvm /usr/lib/llvm; do
  [ -n "$d" ] && [ -x "$d/bin/llvm-config" ] && { PREBUILT=1; LLVM_PREBUILT="$d"; break; }
done

# Never share LLVM's source/build directory through $HOME. CMake caches contain
# absolute paths (including CMAKE_MAKE_PROGRAM), so a shared or copied build is
# exactly what produces references to another checkout's cudaq_local/bin/ninja.
if [ "$PREBUILT" = 0 ]; then
  export LLVM_SOURCE="$LOCAL/llvm-project-src"
  export LLVM_BUILD_FOLDER="build"
fi

# Resolve CUDA before CUDACXX. The previous order expanded an unset CUDA_HOME
# when nvcc was absent, which made `set -u` abort with an unhelpful error.
if [ -z "${CUDA_HOME:-}" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  else
    CUDA_HOME="${CONDA_PREFIX:-/usr/local/cuda}"
  fi
  export CUDA_HOME
fi
if [ -z "${CUDACXX:-}" ]; then
  if command -v nvcc >/dev/null 2>&1; then
    CUDACXX="$(command -v nvcc)"
  else
    CUDACXX="$CUDA_HOME/bin/nvcc"
  fi
elif command -v "$CUDACXX" >/dev/null 2>&1; then
  CUDACXX="$(command -v "$CUDACXX")"
fi
export CUDACXX

# Select smoke-test devices without assuming that every server has GPUs 0,1,2.
# CUDA_VISIBLE_DEVICES values are physical IDs (or UUIDs); CUDA-Q sees their
# dense logical indices and CUDAQ_MQPU_NGPUS is therefore just the list length.
if [ -n "${CUDAQ_MQPU_TEST_GPUS:-}" ]; then
  MQPU_TEST_GPUS="$(tr -d '[:space:]' <<<"$CUDAQ_MQPU_TEST_GPUS")"
elif [ "${CUDA_VISIBLE_DEVICES+x}" = x ]; then
  case "${CUDA_VISIBLE_DEVICES:-}" in
    ""|-1|NoDevFiles) MQPU_TEST_GPUS="" ;;
    *) MQPU_TEST_GPUS="$(tr -d '[:space:]' <<<"$CUDA_VISIBLE_DEVICES")" ;;
  esac
elif command -v nvidia-smi >/dev/null 2>&1; then
  MQPU_TEST_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null |
    awk 'NF {gsub(/[[:space:]]/, ""); printf "%s%s", sep, $0; sep=","}')"
else
  MQPU_TEST_GPUS=""
fi
if [ -n "$MQPU_TEST_GPUS" ]; then
  [[ "$MQPU_TEST_GPUS" != ,* && "$MQPU_TEST_GPUS" != *, &&
     "$MQPU_TEST_GPUS" != *,,* ]] || {
    echo "ERROR: invalid CUDAQ_MQPU_TEST_GPUS list: '$MQPU_TEST_GPUS'" >&2
    exit 1
  }
  MQPU_TEST_QPUS="$(awk -F, '{print NF}' <<<"$MQPU_TEST_GPUS")"
else
  MQPU_TEST_QPUS=0
fi

# The prerequisite scripts expect these variables even when -m skips their
# toolchain installer. Pick the active compiler explicitly if Conda did not.
if [ -z "${CC:-}" ]; then
  CC="$(command -v gcc || command -v cc || true)"
  export CC
fi
if [ -z "${CXX:-}" ]; then
  CXX="$(command -v g++ || command -v c++ || true)"
  export CXX
fi
[ -n "$CC" ] && [ -x "$CC" ] || {
  echo "ERROR: no working C compiler found; install the compilers listed in note.txt." >&2
  exit 1
}
[ -n "$CXX" ] && [ -x "$CXX" ] || {
  echo "ERROR: no working C++ compiler found; install the compilers listed in note.txt." >&2
  exit 1
}

# CUDA 12.4 supports GCC through version 13. Conda currently exports GCC 14 in
# cudaq-env, so prefer an installed compatible system compiler before starting
# the multi-hour LLVM build.
if [ "$PREBUILT" = 0 ]; then
  ACTIVE_CXX="${CXX:-$(command -v c++ || true)}"
  ACTIVE_CXX_BANNER="$("$ACTIVE_CXX" --version 2>/dev/null | head -1 || true)"
  ACTIVE_CXX_MAJOR="$("$ACTIVE_CXX" -dumpfullversion -dumpversion 2>/dev/null | cut -d. -f1 || true)"
  if [[ "$ACTIVE_CXX_BANNER" == *gcc* || "$ACTIVE_CXX_BANNER" == *GCC* ||
        "$ACTIVE_CXX_BANNER" == *g++* || "$ACTIVE_CXX_BANNER" == *G++* ]] &&
     [[ "$ACTIVE_CXX_MAJOR" =~ ^[0-9]+$ ]] && [ "$ACTIVE_CXX_MAJOR" -gt 13 ]; then
    COMPAT_GCC_VERSION=""
    for version in 13 12 11; do
      if command -v "gcc-$version" >/dev/null 2>&1 &&
         command -v "g++-$version" >/dev/null 2>&1; then
        COMPAT_GCC_VERSION="$version"
        break
      fi
    done
    if [ -z "$COMPAT_GCC_VERSION" ]; then
      echo "ERROR: GCC $ACTIVE_CXX_MAJOR is too new for CUDA 12.4 and no GCC 11-13 was found." >&2
      echo "       Install a compatible GCC or set CC, CXX, and CUDAHOSTCXX explicitly." >&2
      exit 1
    fi
    export CC="$(command -v "gcc-$COMPAT_GCC_VERSION")"
    export CXX="$(command -v "g++-$COMPAT_GCC_VERSION")"
    export CUDAHOSTCXX="$CXX"
    if command -v "gfortran-$COMPAT_GCC_VERSION" >/dev/null 2>&1; then
      export FC="$(command -v "gfortran-$COMPAT_GCC_VERSION")"
      export F77="$FC"
    fi
    echo ">> compiler:        GCC $ACTIVE_CXX_MAJOR is unsupported by CUDA 12.4; using GCC $COMPAT_GCC_VERSION"
  fi

  # These are the host-side utilities used by CUDA-Q 0.14.2's source
  # prerequisite builds. The environment recipe installs them in cudaq-env;
  # list every
  # omission together instead of failing hours later in LLVM or zlib.
  missing_tools=()
  for tool in wget tar make m4 autoconf autoreconf automake libtool libtoolize flex bison; do
    command -v "$tool" >/dev/null 2>&1 || missing_tools+=("$tool")
  done
  if [ -z "${FC:-}" ]; then
    FC="$(command -v gfortran || true)"
    export FC
  elif command -v "$FC" >/dev/null 2>&1; then
    FC="$(command -v "$FC")"
    export FC
  fi
  [ -n "${FC:-}" ] && [ -x "$FC" ] || missing_tools+=("gfortran")
  if [ "${#missing_tools[@]}" -ne 0 ]; then
    echo "ERROR: missing source-build tools: ${missing_tools[*]}" >&2
    echo "       Install m4/autoconf/automake/libtool, compilers, flex, and bison" >&2
    echo "       into cudaq-env as in your environment notes, then rerun this script." >&2
    exit 1
  fi
fi

[ -x "$CUDACXX" ] || {
  echo "ERROR: CUDA compiler not found at '$CUDACXX'." >&2
  echo "       Activate cudaq-env from your environment notes, or set CUDA_HOME and CUDACXX." >&2
  exit 1
}

echo ">> install root:    $LOCAL"
echo ">> CUDA-Q source:   $SRC  @ ${CUDAQ_COMMIT}"
echo ">> python:          $PY   (site: $SITE)"
echo ">> mode:            $([ "$PREBUILT" = 1 ] && echo "PREBUILT/container (LLVM @ $LLVM_PREBUILT)" || echo "bare-metal (will build LLVM)")"
echo ">> CUDA toolkit:    $CUDA_HOME  (nvcc: $CUDACXX)"
if [ "$PREBUILT" = 0 ]; then
  echo ">> LLVM source:     $LLVM_SOURCE  (checkout-local)"
fi
if [ -n "$MQPU_TEST_GPUS" ]; then
  echo ">> smoke-test GPUs: $MQPU_TEST_GPUS  ($MQPU_TEST_QPUS logical QPU(s))"
else
  echo ">> smoke-test GPUs: none detected (GPU smoke test will be skipped)"
fi

# ---- self-contained custom backend package ----------------------------------
# A copied project may intentionally omit generated CUDA-Q/build directories
# and custom_backend. Recreate the exact versioned backend sources carried by
# this installer before the source-build preflight validates them.
materialize_packaged_backend() {
  mkdir -p "$PACKAGED_BACKEND"
  "$PY" - "$PACKAGED_BACKEND" <<'PYEOF'
import base64
import hashlib
import io
import math
import os
import sys
import tarfile
import tempfile

destination = os.path.realpath(sys.argv[1])
payload = """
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
9Wf9WX/Wn/Vn/Vl/fuOf/wfO4ipaADACAA==
"""
expected = {'analytic_batch.cuh': '4c962ad92fd0170b5f5acfd94e0607101a38fdd21c346a2155f64f138fca39f0', 'dist_svd.cuh': 'ef1ee6ee0b69665dcb839f40c6373ce660323d2db4e884deeb1dbdc7ec3ed0e6', 'sharded_mps.cuh': '7164197f6f2507631f6bcbe3c2b879c896a5c2399fb21db1377df7f4dd758b66', 'simulator_mps_dist.cu': '247c81580043325d820861daf6b507eb29541cca935fff6116810c3b1dff2e06'}

compressed = base64.b64decode("".join(payload.split()), validate=True)
with tarfile.open(fileobj=io.BytesIO(compressed), mode="r:gz") as archive:
    archive_names = {
        member.name for member in archive.getmembers() if member.isfile()
    }
    if archive_names != set(expected):
        raise SystemExit(
            "ERROR: bundled custom_backend archive has unexpected contents: "
            + ", ".join(sorted(archive_names))
        )
    for filename, wanted_hash in expected.items():
        source = archive.extractfile(filename)
        if source is None:
            raise SystemExit(
                f"ERROR: bundled custom_backend file is missing: {filename}"
            )
        bundled_data = source.read()
        actual_hash = hashlib.sha256(bundled_data).hexdigest()
        if actual_hash != wanted_hash:
            raise SystemExit(
                f"ERROR: bundled custom_backend checksum mismatch: {filename}"
            )

        output_path = os.path.join(destination, filename)
        replacing = os.path.isfile(output_path)
        if replacing:
            with open(output_path, "rb") as existing:
                existing_hash = hashlib.sha256(existing.read()).hexdigest()
            if existing_hash == wanted_hash:
                continue

        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{filename}.", dir=destination
        )
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(bundled_data)
            os.chmod(temporary_path, 0o644)
            os.replace(temporary_path, output_path)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)
        action = "updated" if replacing else "materialized"
        print(f"   {action} custom_backend/{filename}")
PYEOF
}

materialize_packaged_backend

# The versioned archive above is retained for backward-compatible, standalone
# reconstruction. Apply source-level migrations after extraction so a copied
# installer always materializes the current backend implementation even when
# no external custom_backend directory accompanies it.
apply_packaged_backend_migrations() {
  "$PY" - "$PACKAGED_BACKEND/simulator_mps_dist.cu" <<'PYEOF'
import os
import sys
import tempfile

path = os.path.realpath(sys.argv[1])
with open(path, encoding="utf-8") as source:
    text = source.read()

old = """\
    const auto zValues = state.sampleZExpectationsIndependentGpu(
        zWords, shots, zSeeds);
"""
new = """\
    // The Hamiltonian target partitions terms across physical GPUs, but a
    // commuting diagonal partition must still reuse one measurement stream.
    // Every worker deliberately uses the same deterministic stream seed: the
    // prepared replicas therefore produce the same global `shots` bitstrings,
    // while each GPU evaluates only its assigned term masks.  This makes the
    // one-GPU workload identical to the shared-shot target and prevents the
    // old terms*shots sampling explosion.  Other MQPU targets retain their
    // existing independent-term fallback for mixed-basis observations.
#if defined(CUDAQ_MPS_MQPU_HAMILTONIAN_BACKEND)
    const auto zValues = state.sampleZExpectationsGpu(
        zWords, shots, hbatchSeedForShotShard(evaluationSeed, 0));
#else
    const auto zValues = state.sampleZExpectationsIndependentGpu(
        zWords, shots, zSeeds);
#endif
"""
if new not in text:
    if old not in text:
        raise SystemExit(
            "ERROR: cannot migrate packaged Hamiltonian shared-sampling source"
        )
    text = text.replace(old, new, 1)
    descriptor, temporary = tempfile.mkstemp(
        prefix=".simulator_mps_dist.cu.", dir=os.path.dirname(path)
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(text)
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print("   migrated custom_backend/simulator_mps_dist.cu: shared diagonal Hamiltonian samples")
PYEOF
}

apply_packaged_backend_migrations

for backend_source in analytic_batch.cuh dist_svd.cuh sharded_mps.cuh simulator_mps_dist.cu; do
  [ -s "$PACKAGED_BACKEND/$backend_source" ] || {
    echo "ERROR: packaged GPU backend is missing: $PACKAGED_BACKEND/$backend_source" >&2
    exit 1
  }
done

if [ "${CUDAQ_SETUP_PREFLIGHT_ONLY:-0}" = 1 ]; then
  echo ">> preflight complete; CUDAQ_SETUP_PREFLIGHT_ONLY=1, so no source build was started."
  exit 0
fi

# ---- 1. fetch CUDA-Q source (shallow, pinned) -------------------------------
if [ ! -d "$SRC/.git" ]; then
  echo ">> cloning CUDA-Q ..."
  git init -q "$SRC"
  git -C "$SRC" remote add origin "$CUDAQ_REPO"
  if ! git -C "$SRC" fetch --depth 1 origin "$CUDAQ_COMMIT" 2>/dev/null; then
    git -C "$SRC" fetch --depth 1 origin "$CUDAQ_VERSION_TAG"
  fi
  git -C "$SRC" checkout -q FETCH_HEAD
else
  echo ">> CUDA-Q source already present."
fi

# CUDA-Q's prerequisite installer defaults bootstrapped CMake/Ninja to
# /usr/local, and its AWS s2n dependency uses legacy CMake policies. Redirect
# tools into cudaq_local and make the AWS configure compatible with CMake 4.
# Keep these source patches here so a newly cloned tree is fixed immediately.
python3 - "$SRC/scripts/install_prerequisites.sh" <<'PYEOF'
import re
import sys

path = sys.argv[1]
s = open(path).read()
replacements = {
    'bash cmake-install.sh --skip-licence --exclude-subdir --prefix=/usr/local':
        'bash cmake-install.sh --skip-licence --exclude-subdir '
        '--prefix="${CUDAQ_TOOLS_INSTALL_PREFIX:-/usr/local}"',
    'mv build/ninja /usr/local/bin/':
        'mv build/ninja "${CUDAQ_TOOLS_INSTALL_PREFIX:-/usr/local}/bin/"',
    '      -DCMAKE_INSTALL_PREFIX="${AWS_INSTALL_PREFIX}" \\\n'
    '      -DCMAKE_BUILD_TYPE=Release \\\n':
        '      -DCMAKE_INSTALL_PREFIX="${AWS_INSTALL_PREFIX}" \\\n'
        '      -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \\\n'
        '      -DCMAKE_BUILD_TYPE=Release \\\n',
}
patched_markers = (
    '--prefix="${CUDAQ_TOOLS_INSTALL_PREFIX:-/usr/local}"',
    'mv build/ninja "${CUDAQ_TOOLS_INSTALL_PREFIX:-/usr/local}/bin/"',
    '-DCMAKE_POLICY_VERSION_MINIMUM=3.5',
    'Local-only build: do not invoke a system package manager.',
    'function remove_temp_installs {\n  :\n}',
)
changed = False
for old, new in replacements.items():
    if old in s:
        s = s.replace(old, new, 1)
        changed = True
if 'Local-only build: do not invoke a system package manager.' not in s:
    pattern = (
        r'function temp_install_if_command_unknown \{.*?\n\}'
        r'\n\nfunction remove_temp_installs'
    )
    replacement = '''function temp_install_if_command_unknown {
  if [ ! -x "$(command -v "$1")" ]; then
    # Local-only build: do not invoke a system package manager.
    echo "ERROR: required build tool '$1' is missing; install it before running setup_local_cudaq.sh." >&2
    return 1
  fi
}

function remove_temp_installs'''
    s, count = re.subn(pattern, replacement, s, count=1, flags=re.DOTALL)
    if count != 1:
        print("   ERROR: prerequisite package-manager function not found",
              file=sys.stderr)
        sys.exit(1)
    changed = True
if 'function remove_temp_installs {\n  :\n}' not in s:
    pattern = r'function remove_temp_installs \{.*?\n\}'
    replacement = '''function remove_temp_installs {
  :
}'''
    s, count = re.subn(pattern, replacement, s, count=1, flags=re.DOTALL)
    if count != 1:
        print("   ERROR: prerequisite cleanup function not found",
              file=sys.stderr)
        sys.exit(1)
    changed = True
if not all(marker in s for marker in patched_markers):
    print("   ERROR: prerequisite tool install anchors not found", file=sys.stderr)
    sys.exit(1)
elif changed:
    open(path, "w").write(s)
    print("   patched prerequisite installer compatibility")
else:
    print("   prerequisite installer compatibility already patched")
PYEOF

# ---- 2. write the multi-GPU MPS backend into the cutensornet dir ------------
echo ">> writing tensornet-mps-mgpu backend sources ..."
cat > "$BACKEND/dist_svd.cuh" <<'MGPU_DIST_SVD_CUH_EOF'
// Reusable distributed randomized truncated SVD (cuBLAS/cuSOLVER/NCCL).
// Header form so both the SVD self-test and the sharded-MPS engine can use it.
// Works for G>=1 GPUs: with G==1 it is a single-GPU randomized truncated SVD
// (NCCL allreduce is skipped).  All GPU matrices are COLUMN-MAJOR.
#pragma once

#include <cublas_v2.h>
#include <cuComplex.h>
#include <cusolverDn.h>
#include <nccl.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <complex>
#include <random>
#include <vector>
#include <algorithm>

#ifndef CUDA_CHECK
#define CUDA_CHECK(x) do { cudaError_t e=(x); if(e){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(1);} }while(0)
#define CUBLAS_CHECK(x) do { cublasStatus_t s=(x); if(s){fprintf(stderr,"cuBLAS %s:%d %d\n",__FILE__,__LINE__,(int)s);exit(1);} }while(0)
#define CUSOLVER_CHECK(x) do { cusolverStatus_t s=(x); if(s){fprintf(stderr,"cuSOLVER %s:%d %d\n",__FILE__,__LINE__,(int)s);exit(1);} }while(0)
#define NCCL_CHECK(x) do { ncclResult_t r=(x); if(r!=ncclSuccess){fprintf(stderr,"NCCL %s:%d %s\n",__FILE__,__LINE__,ncclGetErrorString(r));exit(1);} }while(0)
#endif

using cdouble = cuDoubleComplex;
static const cdouble C_ONE  = make_cuDoubleComplex(1.0, 0.0);
static const cdouble C_ZERO = make_cuDoubleComplex(0.0, 0.0);

struct GpuCtx {
  int dev;
  cudaStream_t stream;
  cublasHandle_t blas;
  cusolverDnHandle_t solver;
  ncclComm_t comm;   // unused when the call uses a single GPU
};

static inline void allreduceSum(std::vector<GpuCtx>& ctx, std::vector<cdouble*>& bufs,
                                size_t count) {
  if (ctx.size() == 1) return;   // single GPU: buffer already holds the full sum
  NCCL_CHECK(ncclGroupStart());
  for (size_t i = 0; i < ctx.size(); ++i) {
    CUDA_CHECK(cudaSetDevice(ctx[i].dev));
    NCCL_CHECK(ncclAllReduce(bufs[i], bufs[i], count * 2, ncclDouble, ncclSum,
                             ctx[i].comm, ctx[i].stream));
  }
  NCCL_CHECK(ncclGroupEnd());
  for (auto& c : ctx) { CUDA_CHECK(cudaSetDevice(c.dev)); CUDA_CHECK(cudaStreamSynchronize(c.stream)); }
}

static inline void qrColumns(GpuCtx& g, int m, int l, const cdouble* A, cdouble* Qout) {
  CUDA_CHECK(cudaSetDevice(g.dev));
  CUDA_CHECK(cudaMemcpyAsync(Qout, A, sizeof(cdouble)*(size_t)m*l, cudaMemcpyDeviceToDevice, g.stream));
  cdouble* tau; CUDA_CHECK(cudaMalloc(&tau, sizeof(cdouble)*l));
  int lwork = 0; CUSOLVER_CHECK(cusolverDnZgeqrf_bufferSize(g.solver, m, l, Qout, m, &lwork));
  int lwork2 = 0; CUSOLVER_CHECK(cusolverDnZungqr_bufferSize(g.solver, m, l, l, Qout, m, tau, &lwork2));
  if (lwork2 > lwork) lwork = lwork2;
  cdouble* work; CUDA_CHECK(cudaMalloc(&work, sizeof(cdouble)*lwork));
  int* info;     CUDA_CHECK(cudaMalloc(&info, sizeof(int)));
  CUSOLVER_CHECK(cusolverDnZgeqrf(g.solver, m, l, Qout, m, tau, work, lwork, info));
  CUSOLVER_CHECK(cusolverDnZungqr(g.solver, m, l, l, Qout, m, tau, work, lwork, info));
  CUDA_CHECK(cudaStreamSynchronize(g.stream));
  CUDA_CHECK(cudaFree(tau)); CUDA_CHECK(cudaFree(work)); CUDA_CHECK(cudaFree(info));
}

static inline void heig(GpuCtx& g, int l, cdouble* C, double* w_host) {
  CUDA_CHECK(cudaSetDevice(g.dev));
  double* w; CUDA_CHECK(cudaMalloc(&w, sizeof(double)*l));
  int lwork=0;
  CUSOLVER_CHECK(cusolverDnZheevd_bufferSize(g.solver, CUSOLVER_EIG_MODE_VECTOR,
                  CUBLAS_FILL_MODE_LOWER, l, C, l, w, &lwork));
  cdouble* work; CUDA_CHECK(cudaMalloc(&work, sizeof(cdouble)*lwork));
  int* info; CUDA_CHECK(cudaMalloc(&info, sizeof(int)));
  CUSOLVER_CHECK(cusolverDnZheevd(g.solver, CUSOLVER_EIG_MODE_VECTOR,
                  CUBLAS_FILL_MODE_LOWER, l, C, l, w, work, lwork, info));
  CUDA_CHECK(cudaStreamSynchronize(g.stream));
  CUDA_CHECK(cudaMemcpy(w_host, w, sizeof(double)*l, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(w)); CUDA_CHECK(cudaFree(work)); CUDA_CHECK(cudaFree(info));
}

static inline cdouble* peerCopy(int srcDev, const cdouble* src, int dstDev, size_t n) {
  cdouble* dst; CUDA_CHECK(cudaSetDevice(dstDev)); CUDA_CHECK(cudaMalloc(&dst, sizeof(cdouble)*n));
  CUDA_CHECK(cudaMemcpyPeer(dst, dstDev, src, srcDev, sizeof(cdouble)*n));
  return dst;
}

__global__ static void scaleRowsKernel(cdouble* B, int r, int ncols, const double* inv) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  if (idx >= r*ncols) return;
  int row = idx % r;
  B[idx].x *= inv[row]; B[idx].y *= inv[row];
}

struct SvdResult {
  std::vector<cdouble> U;   // m x k  (host, column-major)
  std::vector<double>  S;   // k
  std::vector<cdouble> Vh;  // k x n  (host, column-major, gathered)
  int k;
};

// Distributed (or single-GPU) randomized truncated SVD of a column-sharded M.
static inline SvdResult distSvd(std::vector<GpuCtx>& ctx, std::vector<cdouble*>& blocks,
                  const std::vector<int>& ng, int m, int n,
                  int maxBond, double absCut, double relCut, int oversample,
                  unsigned seed) {
  int G = (int)ctx.size();
  int root = 0;
  int l = std::min(std::min(maxBond + oversample, m), n);

  std::vector<cdouble*> Y(G);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int i = 0; i < G; ++i) {
    CUDA_CHECK(cudaSetDevice(ctx[i].dev));
    std::vector<cdouble> omh((size_t)ng[i]*l);
    for (auto& z : omh) z = make_cuDoubleComplex(nd(rng), nd(rng));
    cdouble* om; CUDA_CHECK(cudaMalloc(&om, sizeof(cdouble)*omh.size()));
    CUDA_CHECK(cudaMemcpy(om, omh.data(), sizeof(cdouble)*omh.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&Y[i], sizeof(cdouble)*(size_t)m*l));
    CUBLAS_CHECK(cublasZgemm(ctx[i].blas, CUBLAS_OP_N, CUBLAS_OP_N, m, l, ng[i],
                  &C_ONE, blocks[i], m, om, ng[i], &C_ZERO, Y[i], m));
    CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
    CUDA_CHECK(cudaFree(om));
  }
  allreduceSum(ctx, Y, (size_t)m*l);

  std::vector<cdouble*> Q(G);
  CUDA_CHECK(cudaSetDevice(ctx[root].dev));
  CUDA_CHECK(cudaMalloc(&Q[root], sizeof(cdouble)*(size_t)m*l));
  qrColumns(ctx[root], m, l, Y[root], Q[root]);
  for (int i = 0; i < G; ++i) if (i != root)
    Q[i] = peerCopy(ctx[root].dev, Q[root], ctx[i].dev, (size_t)m*l);

  std::vector<cdouble*> B(G), Cpart(G);
  for (int i = 0; i < G; ++i) {
    CUDA_CHECK(cudaSetDevice(ctx[i].dev));
    CUDA_CHECK(cudaMalloc(&B[i], sizeof(cdouble)*(size_t)l*ng[i]));
    CUBLAS_CHECK(cublasZgemm(ctx[i].blas, CUBLAS_OP_C, CUBLAS_OP_N, l, ng[i], m,
                  &C_ONE, Q[i], m, blocks[i], m, &C_ZERO, B[i], l));
    CUDA_CHECK(cudaMalloc(&Cpart[i], sizeof(cdouble)*(size_t)l*l));
    CUBLAS_CHECK(cublasZgemm(ctx[i].blas, CUBLAS_OP_N, CUBLAS_OP_C, l, l, ng[i],
                  &C_ONE, B[i], l, B[i], l, &C_ZERO, Cpart[i], l));
    CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
  }
  allreduceSum(ctx, Cpart, (size_t)l*l);

  std::vector<double> w(l);
  heig(ctx[root], l, Cpart[root], w.data());
  std::vector<double> S(l);
  for (int i = 0; i < l; ++i) S[i] = std::sqrt(std::max(0.0, w[l-1-i]));
  double smax = S.empty()?0.0:S[0];
  double thresh = std::max(absCut, relCut*smax);
  int k = 0; for (int i=0;i<l;++i) if (S[i] > thresh) ++k;
  if (k < 1) k = 1; if (k > maxBond) k = maxBond; if (k > l) k = l;

  std::vector<cdouble> Cvec((size_t)l*l);
  CUDA_CHECK(cudaSetDevice(ctx[root].dev));
  CUDA_CHECK(cudaMemcpy(Cvec.data(), Cpart[root], sizeof(cdouble)*(size_t)l*l, cudaMemcpyDeviceToHost));
  std::vector<cdouble> Uhat((size_t)l*k);
  for (int c = 0; c < k; ++c) { int src = l-1-c;
    for (int rrow = 0; rrow < l; ++rrow) Uhat[(size_t)c*l + rrow] = Cvec[(size_t)src*l + rrow]; }
  cdouble* dUhat; CUDA_CHECK(cudaMalloc(&dUhat, sizeof(cdouble)*(size_t)l*k));
  CUDA_CHECK(cudaMemcpy(dUhat, Uhat.data(), sizeof(cdouble)*(size_t)l*k, cudaMemcpyHostToDevice));

  SvdResult res; res.k = k; res.S.assign(S.begin(), S.begin()+k);
  cdouble* dU; CUDA_CHECK(cudaMalloc(&dU, sizeof(cdouble)*(size_t)m*k));
  CUBLAS_CHECK(cublasZgemm(ctx[root].blas, CUBLAS_OP_N, CUBLAS_OP_N, m, k, l,
                &C_ONE, Q[root], m, dUhat, l, &C_ZERO, dU, m));
  res.U.resize((size_t)m*k);
  CUDA_CHECK(cudaMemcpy(res.U.data(), dU, sizeof(cdouble)*(size_t)m*k, cudaMemcpyDeviceToHost));

  std::vector<double> invS(k); for (int i=0;i<k;++i) invS[i] = S[i]>0? 1.0/S[i] : 0.0;
  res.Vh.assign((size_t)k*n, C_ZERO);
  int colOffset = 0;
  for (int i = 0; i < G; ++i) {
    CUDA_CHECK(cudaSetDevice(ctx[i].dev));
    cdouble* UhatI = (i==root)? dUhat : peerCopy(ctx[root].dev, dUhat, ctx[i].dev, (size_t)l*k);
    double* dInv; CUDA_CHECK(cudaMalloc(&dInv, sizeof(double)*k));
    CUDA_CHECK(cudaMemcpy(dInv, invS.data(), sizeof(double)*k, cudaMemcpyHostToDevice));
    cdouble* Vhg; CUDA_CHECK(cudaMalloc(&Vhg, sizeof(cdouble)*(size_t)k*ng[i]));
    CUBLAS_CHECK(cublasZgemm(ctx[i].blas, CUBLAS_OP_C, CUBLAS_OP_N, k, ng[i], l,
                  &C_ONE, UhatI, l, B[i], l, &C_ZERO, Vhg, k));
    int threads=256, blocks_=((k*ng[i])+threads-1)/threads;
    scaleRowsKernel<<<blocks_,threads,0,ctx[i].stream>>>(Vhg, k, ng[i], dInv);
    CUDA_CHECK(cudaStreamSynchronize(ctx[i].stream));
    std::vector<cdouble> Vhh((size_t)k*ng[i]);
    CUDA_CHECK(cudaMemcpy(Vhh.data(), Vhg, sizeof(cdouble)*(size_t)k*ng[i], cudaMemcpyDeviceToHost));
    for (int c=0;c<ng[i];++c) for (int r=0;r<k;++r)
      res.Vh[(size_t)(colOffset+c)*k + r] = Vhh[(size_t)c*k + r];
    colOffset += ng[i];
    CUDA_CHECK(cudaFree(dInv)); CUDA_CHECK(cudaFree(Vhg));
    if (i!=root) CUDA_CHECK(cudaFree(UhatI));
  }
  for (int i=0;i<G;++i){ CUDA_CHECK(cudaSetDevice(ctx[i].dev)); CUDA_CHECK(cudaFree(Y[i])); CUDA_CHECK(cudaFree(Q[i])); CUDA_CHECK(cudaFree(B[i])); CUDA_CHECK(cudaFree(Cpart[i])); }
  CUDA_CHECK(cudaSetDevice(ctx[root].dev)); CUDA_CHECK(cudaFree(dUhat)); CUDA_CHECK(cudaFree(dU));
  return res;
}
MGPU_DIST_SVD_CUH_EOF

cat > "$BACKEND/sharded_mps.cuh" <<'MGPU_SHARDED_MPS_CUH_EOF'
// Sharded-MPS engine (header): eager explicit chain across GPUs.
// Used by the self-test (sharded_mps.cu) and the NVQIR wrapper (milestone 3).
//  - chain sharded by contiguous segments across GPUs (memory pooling)
//  - 1q gates local; adjacent 2q gates via custom contraction + truncated SVD
//  - arbitrary-pair 2q gates via SWAP routing
//  - <psi|Pauli-string|psi> expectation (for VQE energy)
#pragma once
#include "dist_svd.cuh"
#include <string>
#include <algorithm>
#include <cstdlib>

__global__ static void k_apply1q(const cdouble* A, const cdouble* U, cdouble* out,
                                 int Dl, int Dr) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  int total = Dl*2*Dr; if (idx>=total) return;
  int c = idx % Dr; int t = idx/Dr; int x = t%2; int l = t/2;
  cdouble acc = make_cuDoubleComplex(0.0,0.0);
  for (int i=0;i<2;++i) acc = cuCadd(acc, cuCmul(U[x*2+i], A[(l*2+i)*Dr + c]));
  out[(l*2+x)*Dr + c] = acc;
}

__global__ static void k_buildM(cdouble* M, const cdouble* A, const cdouble* B,
                               const cdouble* G, int Dl, int Dc, int Dr) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  int total = Dl*2*2*Dr; if (idx>=total) return;
  int r = idx % Dr; int t = idx/Dr; int J = t%2; t/=2; int I = t%2; int l = t/2;
  cdouble acc = make_cuDoubleComplex(0.0,0.0);
  for (int i=0;i<2;++i) for (int j=0;j<2;++j) {
    cdouble g = G[(I*2+J)*4 + (i*2+j)];
    if (g.x==0.0 && g.y==0.0) continue;
    cdouble s = make_cuDoubleComplex(0.0,0.0);
    for (int c=0;c<Dc;++c) s = cuCadd(s, cuCmul(A[(l*2+i)*Dc + c], B[(c*2+j)*Dr + r]));
    acc = cuCadd(acc, cuCmul(g, s));
  }
  int row = l*2+I, col = J*Dr + r, m = 2*Dl;
  M[row + (size_t)col*m] = acc;
}

// ---- GPU-side Pauli expectation (stage 1) ----------------------------------
// Left-to-right transfer: E_{s+1} = A_s^dagger (P_s) E_s A_s, kept on-device.
// Two O(chi^3) sweeps per site (vs the old host O(chi^4) quadruple loop), all
// on the GPU that owns the site; the environment E is peer-copied across GPU
// boundaries. Indexing mirrors the validated host version exactly.
//   k_transL:  R[a,ip,bp] = sum_ap E[a,ap] A[ap,ip,bp]          (contract left bond)
//   k_applyP:  S[a,i,bp]  = sum_ip P[i,ip] R[a,ip,bp]           (apply Pauli)
//   k_transR:  newE[b,bp] = sum_{a,i} conj(A[a,i,b]) S[a,i,bp]  (contract bra)
__global__ static void k_transL(const cdouble* E, const cdouble* A, cdouble* R,
                                int Dl, int Dr) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  if (idx >= Dl*2*Dr) return;
  int bp = idx % Dr; int t = idx / Dr; int ip = t % 2; int a = t / 2;
  cdouble acc = make_cuDoubleComplex(0,0);
  for (int ap = 0; ap < Dl; ++ap)
    acc = cuCadd(acc, cuCmul(E[a*Dl + ap], A[(ap*2+ip)*Dr + bp]));
  R[(a*2+ip)*Dr + bp] = acc;
}
__global__ static void k_applyP(const cdouble* R, cdouble* S, int Dl, int Dr,
                                cdouble p00, cdouble p01, cdouble p10, cdouble p11) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  if (idx >= Dl*2*Dr) return;
  int bp = idx % Dr; int t = idx / Dr; int i = t % 2; int a = t / 2;
  cdouble r0 = R[(a*2+0)*Dr + bp], r1 = R[(a*2+1)*Dr + bp];
  cdouble pi0 = (i==0)?p00:p10, pi1 = (i==0)?p01:p11;
  S[(a*2+i)*Dr + bp] = cuCadd(cuCmul(pi0, r0), cuCmul(pi1, r1));
}
__global__ static void k_transR(const cdouble* A, const cdouble* S, cdouble* newE,
                                int Dl, int Dr) {
  int idx = blockIdx.x*blockDim.x + threadIdx.x;
  if (idx >= Dr*Dr) return;
  int bp = idx % Dr; int b = idx / Dr;
  cdouble acc = make_cuDoubleComplex(0,0);
  int rows = Dl*2;
  for (int t = 0; t < rows; ++t)
    acc = cuCadd(acc, cuCmul(cuConj(A[t*Dr + b]), S[t*Dr + bp]));
  newE[b*Dr + bp] = acc;
}
// 2x2 Pauli matrix elements P[i][ip] (bra index i, ket index ip)
static inline void pauliMat(char p, cdouble& p00, cdouble& p01,
                            cdouble& p10, cdouble& p11) {
  p00 = p01 = p10 = p11 = make_cuDoubleComplex(0,0);
  switch (p) {
    case 'X': p01 = make_cuDoubleComplex(1,0);  p10 = make_cuDoubleComplex(1,0);  break;
    case 'Y': p01 = make_cuDoubleComplex(0,-1); p10 = make_cuDoubleComplex(0,1);  break;
    case 'Z': p00 = make_cuDoubleComplex(1,0);  p11 = make_cuDoubleComplex(-1,0); break;
    default:  p00 = make_cuDoubleComplex(1,0);  p11 = make_cuDoubleComplex(1,0);  break; // I
  }
}

struct Site { cdouble* d; int Dl, Dr, dev; };   // physical dim = 2

// Per-thread persistent GPU context pool: NCCL communicators + cuBLAS / cuSOLVER
// handles + streams, created ONCE per thread for the (fixed) GPU set and reused
// by every ShardedMPS on that thread. Previously these were created per circuit
// execution and never destroyed, leaking NCCL communicators (and their proxy
// threads) until pthread_create failed with EAGAIN ("Resource temporarily
// unavailable") partway through a long VQE run. thread_local keeps it correct
// for the multi-threaded SubspaceVQE path (NCCL comms aren't safe to share
// across threads), while bounding total comms to one set per worker thread.
static std::vector<GpuCtx>& shardedGpuPool(const std::vector<int>& gpu_ids) {
  static thread_local std::vector<GpuCtx> pool;
  if (pool.empty()) {
    int G = (int)gpu_ids.size();
    pool.resize(G);
    if (G > 1) {
      // Multi-GPU: init NCCL communicators for cross-GPU allreduce / peer copies.
      std::vector<int> devs = gpu_ids;
      ncclComm_t* comms = new ncclComm_t[G];
      NCCL_CHECK(ncclCommInitAll(comms, G, devs.data()));
      for (int i = 0; i < G; ++i) {
        pool[i].dev = gpu_ids[i]; CUDA_CHECK(cudaSetDevice(pool[i].dev));
        CUDA_CHECK(cudaStreamCreate(&pool[i].stream));
        CUBLAS_CHECK(cublasCreate(&pool[i].blas)); CUBLAS_CHECK(cublasSetStream(pool[i].blas, pool[i].stream));
        CUSOLVER_CHECK(cusolverDnCreate(&pool[i].solver)); CUSOLVER_CHECK(cusolverDnSetStream(pool[i].solver, pool[i].stream));
        pool[i].comm = comms[i];
      }
      delete[] comms;
    } else {
      // Single GPU: no NCCL needed. allreduceSum and peer-copies in dist_svd.cuh
      // and expectPauli/expectPauliBatch are already guarded by G==1 checks.
      pool[0].dev = gpu_ids[0]; CUDA_CHECK(cudaSetDevice(pool[0].dev));
      CUDA_CHECK(cudaStreamCreate(&pool[0].stream));
      CUBLAS_CHECK(cublasCreate(&pool[0].blas)); CUBLAS_CHECK(cublasSetStream(pool[0].blas, pool[0].stream));
      CUSOLVER_CHECK(cusolverDnCreate(&pool[0].solver)); CUSOLVER_CHECK(cusolverDnSetStream(pool[0].solver, pool[0].stream));
      pool[0].comm = nullptr;
    }
  }
  return pool;
}

struct ShardedMPS {
  int n;
  std::vector<int> gpu_ids;
  std::vector<Site> site;
  std::vector<int> owner;
  std::vector<GpuCtx> ctx;
  int maxBond; double absCut, relCut; unsigned seedCounter = 1;
  bool distributedBoundary = false;   // true -> cross-GPU bonds use G>1 distSvd

  ShardedMPS(int nqubits, std::vector<int> gids, int maxB, double aC, double rC)
      : n(nqubits), gpu_ids(gids), maxBond(maxB), absCut(aC), relCut(rC) {
    int G = gpu_ids.size();
    // Share the persistent comms/handles (copies handle values; not owned here).
    ctx = shardedGpuPool(gpu_ids);
    owner.resize(n);
    for (int s=0;s<n;++s) owner[s] = gpu_ids[(long long)s*G/n];
    site.resize(n);
    for (int s=0;s<n;++s){ int dev=owner[s]; CUDA_CHECK(cudaSetDevice(dev));
      cdouble h[2]={make_cuDoubleComplex(1,0), make_cuDoubleComplex(0,0)};
      cdouble* d; CUDA_CHECK(cudaMalloc(&d, sizeof(cdouble)*2));
      CUDA_CHECK(cudaMemcpy(d,h,sizeof(cdouble)*2,cudaMemcpyHostToDevice));
      site[s]={d,1,1,dev}; }
  }

  // Free only this instance's site tensors. The comms/cuBLAS/cuSOLVER handles in
  // ctx belong to the persistent pool (shardedGpuPool) and are reused, so they
  // must NOT be destroyed here. No CUDA_CHECK (never throw from a destructor).
  ~ShardedMPS(){
    for (auto& st : site) if (st.d){ cudaSetDevice(st.dev); cudaFree(st.d); st.d=nullptr; }
  }

  GpuCtx& ctxOf(int dev){ for(auto&c:ctx) if(c.dev==dev) return c; return ctx[0]; }

  void resetZero(){
    for (int s=0;s<n;++s){ CUDA_CHECK(cudaSetDevice(site[s].dev)); CUDA_CHECK(cudaFree(site[s].d));
      cdouble h[2]={make_cuDoubleComplex(1,0), make_cuDoubleComplex(0,0)};
      cdouble* d; CUDA_CHECK(cudaMalloc(&d,sizeof(cdouble)*2));
      CUDA_CHECK(cudaMemcpy(d,h,sizeof(cdouble)*2,cudaMemcpyHostToDevice));
      site[s]={d,1,1,owner[s]}; }
  }

  void apply1q(const std::vector<std::complex<double>>& U, int s){
    int dev=site[s].dev; CUDA_CHECK(cudaSetDevice(dev));
    cdouble* Ud; CUDA_CHECK(cudaMalloc(&Ud,sizeof(cdouble)*4));
    CUDA_CHECK(cudaMemcpy(Ud,U.data(),sizeof(cdouble)*4,cudaMemcpyHostToDevice));
    int Dl=site[s].Dl, Dr=site[s].Dr; size_t sz=(size_t)Dl*2*Dr;
    cdouble* out; CUDA_CHECK(cudaMalloc(&out,sizeof(cdouble)*sz));
    int th=256, bl=(Dl*2*Dr+th-1)/th;
    k_apply1q<<<bl,th>>>(site[s].d, Ud, out, Dl, Dr); CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(site[s].d)); CUDA_CHECK(cudaFree(Ud)); site[s].d=out;
  }

  // adjacent 2q gate on (s,s+1); G4 row-major 4x4 [(I*2+J)*4+(i*2+j)]
  void apply2q(const std::vector<std::complex<double>>& G4, int s){
    int ldev=site[s].dev, rdev=site[s+1].dev, work=ldev;
    int Dl=site[s].Dl, Dc=site[s].Dr, Dr=site[s+1].Dr;
    CUDA_CHECK(cudaSetDevice(work));
    cdouble* A = site[s].d;
    cdouble* B = (rdev==work)? site[s+1].d : peerCopy(rdev, site[s+1].d, work, (size_t)Dc*2*Dr);
    cdouble* Gd; CUDA_CHECK(cudaMalloc(&Gd,sizeof(cdouble)*16));
    CUDA_CHECK(cudaMemcpy(Gd,G4.data(),sizeof(cdouble)*16,cudaMemcpyHostToDevice));
    int m=2*Dl, ncol=2*Dr;
    cdouble* M; CUDA_CHECK(cudaMalloc(&M,sizeof(cdouble)*(size_t)m*ncol));
    int th=256, bl=(Dl*2*2*Dr+th-1)/th;
    k_buildM<<<bl,th>>>(M,A,B,Gd,Dl,Dc,Dr); CUDA_CHECK(cudaDeviceSynchronize());

    // Single-GPU truncated SVD. (Stage 3 -- a distributed-SVD path scattering M
    // across all GPUs -- was implemented and validated to 1.4e-15, but on PCIe
    // (no NVLink) at chi<=512 the per-gate NCCL communication outweighed the
    // O(chi^3/G) compute saving, so it is DISABLED. The multi-GPU distSvd routine
    // remains in dist_svd.cuh if revisited on NVLink / very large chi.)
    std::vector<GpuCtx> one{ctxOf(work)};
    std::vector<cdouble*> blk{M}; std::vector<int> ng{ncol};
    SvdResult r = distSvd(one, blk, ng, m, ncol, maxBond, absCut, relCut, 10, seedCounter++);
    int k=r.k;

    std::vector<cdouble> hA((size_t)Dl*2*k);
    for (int l=0;l<Dl;++l) for(int I=0;I<2;++I) for(int c=0;c<k;++c)
      hA[(size_t)(l*2+I)*k + c] = r.U[(size_t)c*m + (l*2+I)];
    std::vector<cdouble> hB((size_t)k*2*Dr);
    for (int c=0;c<k;++c) for(int J=0;J<2;++J) for(int rr=0;rr<Dr;++rr){
      cdouble v = r.Vh[(size_t)(J*Dr+rr)*k + c];
      hB[(size_t)(c*2+J)*Dr + rr] = make_cuDoubleComplex(r.S[c]*v.x, r.S[c]*v.y);
    }
    CUDA_CHECK(cudaFree(site[s].d));
    CUDA_CHECK(cudaSetDevice(ldev)); cdouble* dA; CUDA_CHECK(cudaMalloc(&dA,sizeof(cdouble)*hA.size()));
    CUDA_CHECK(cudaMemcpy(dA,hA.data(),sizeof(cdouble)*hA.size(),cudaMemcpyHostToDevice));
    site[s].d=dA; site[s].Dl=Dl; site[s].Dr=k;
    CUDA_CHECK(cudaFree(site[s+1].d));
    CUDA_CHECK(cudaSetDevice(rdev)); cdouble* dB; CUDA_CHECK(cudaMalloc(&dB,sizeof(cdouble)*hB.size()));
    CUDA_CHECK(cudaMemcpy(dB,hB.data(),sizeof(cdouble)*hB.size(),cudaMemcpyHostToDevice));
    site[s+1].d=dB; site[s+1].Dl=k; site[s+1].Dr=Dr;
    CUDA_CHECK(cudaSetDevice(work)); CUDA_CHECK(cudaFree(M)); CUDA_CHECK(cudaFree(Gd));
    if (rdev!=work) CUDA_CHECK(cudaFree(B));
  }

  static std::vector<std::complex<double>> swapMat(){
    std::vector<std::complex<double>> S(16,0.0);
    for(int I=0;I<2;++I)for(int J=0;J<2;++J)for(int i=0;i<2;++i)for(int j=0;j<2;++j)
      S[(I*2+J)*4+(i*2+j)] = (I==j && J==i)?1.0:0.0;
    return S;
  }
  static std::vector<std::complex<double>> swapOperands(const std::vector<std::complex<double>>& G){
    std::vector<std::complex<double>> H(16);
    for(int I=0;I<2;++I)for(int J=0;J<2;++J)for(int i=0;i<2;++i)for(int j=0;j<2;++j)
      H[(I*2+J)*4+(i*2+j)] = G[(J*2+I)*4+(j*2+i)];
    return H;
  }

  // arbitrary-pair 2q gate on qubits (a,b) via SWAP routing
  void applyTwoQubit(const std::vector<std::complex<double>>& G4, int a, int b){
    if (a==b) throw std::runtime_error("2q gate on same qubit");
    if (a>b){ applyTwoQubit(swapOperands(G4), b, a); return; }
    static const std::vector<std::complex<double>> SW = swapMat();
    for (int x=b; x>a+1; --x) apply2q(SW, x-1);   // bring qubit b down to a+1
    apply2q(G4, a);
    for (int x=a+1; x<b; ++x) apply2q(SW, x);      // restore order
  }

  // GPU-side <psi|P|psi> for a Pauli string (exact, any chi). Environment E is
  // kept on-device; two O(chi^3) kernel sweeps per site on the owning GPU, with
  // E peer-copied across GPU boundaries.
  std::complex<double> expectPauli(const std::string& paulis){
    int Edev = site[0].dev;
    CUDA_CHECK(cudaSetDevice(Edev));
    cdouble* E; CUDA_CHECK(cudaMalloc(&E, sizeof(cdouble)));
    cdouble one = make_cuDoubleComplex(1,0);
    CUDA_CHECK(cudaMemcpy(E, &one, sizeof(cdouble), cudaMemcpyHostToDevice));
    int dimE = 1;
    const int TH = 256;
    for (int s = 0; s < n; ++s) {
      int dev = site[s].dev, Dl = site[s].Dl, Dr = site[s].Dr;
      if (Edev != dev) {  // bring environment to the GPU that owns this site
        CUDA_CHECK(cudaSetDevice(dev));
        cdouble* E2; CUDA_CHECK(cudaMalloc(&E2, sizeof(cdouble)*(size_t)dimE*dimE));
        CUDA_CHECK(cudaMemcpyPeer(E2, dev, E, Edev, sizeof(cdouble)*(size_t)dimE*dimE));
        CUDA_CHECK(cudaSetDevice(Edev)); CUDA_CHECK(cudaFree(E));
        E = E2; Edev = dev;
      }
      CUDA_CHECK(cudaSetDevice(dev));
      cdouble *R, *S, *newE;
      CUDA_CHECK(cudaMalloc(&R,    sizeof(cdouble)*(size_t)Dl*2*Dr));
      CUDA_CHECK(cudaMalloc(&S,    sizeof(cdouble)*(size_t)Dl*2*Dr));
      CUDA_CHECK(cudaMalloc(&newE, sizeof(cdouble)*(size_t)Dr*Dr));
      char p = paulis.empty() ? 'I' : paulis[s];
      cdouble p00,p01,p10,p11; pauliMat(p, p00,p01,p10,p11);
      k_transL<<<(Dl*2*Dr+TH-1)/TH, TH>>>(E, site[s].d, R, Dl, Dr);
      k_applyP<<<(Dl*2*Dr+TH-1)/TH, TH>>>(R, S, Dl, Dr, p00,p01,p10,p11);
      k_transR<<<(Dr*Dr+TH-1)/TH, TH>>>(site[s].d, S, newE, Dl, Dr);
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaFree(R)); CUDA_CHECK(cudaFree(S)); CUDA_CHECK(cudaFree(E));
      E = newE; dimE = Dr;  // Edev stays = dev
    }
    cdouble res; CUDA_CHECK(cudaSetDevice(Edev));
    CUDA_CHECK(cudaMemcpy(&res, E, sizeof(cdouble), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(E));
    return std::complex<double>(res.x, res.y);
  }

  // Stage 2: batched Pauli expectations via a GPU-segment pipeline. Each
  // contiguous GPU segment is a pipeline stage; the per-term environment flows
  // left->right, so after the pipeline fills, every segment (GPU) is working on
  // a different term concurrently. Returns <psi|P_k|psi> for each word.
  std::vector<std::complex<double>> expectPauliBatch(const std::vector<std::string>& words){
    int T = (int)words.size();
    std::vector<std::complex<double>> result(T, std::complex<double>(0,0));
    if (T == 0) return result;

    // ---- contiguous segments from owner[] (one pipeline stage per segment) --
    struct Seg { int dev, s0, s1, dIn, dOut, maxRS, maxB; };
    std::vector<Seg> segs;
    for (int s = 0; s < n; ) {
      int d = site[s].dev, s0 = s;
      while (s < n && site[s].dev == d) ++s;
      Seg sg; sg.dev = d; sg.s0 = s0; sg.s1 = s;
      sg.dIn = site[s0].Dl; sg.dOut = site[s-1].Dr;
      sg.maxRS = 0; sg.maxB = std::max(sg.dIn, sg.dOut);
      for (int k = s0; k < s; ++k) {
        sg.maxRS = std::max(sg.maxRS, site[k].Dl*2*site[k].Dr);
        sg.maxB  = std::max(sg.maxB, std::max(site[k].Dl, site[k].Dr));
      }
      segs.push_back(sg);
    }
    int G = (int)segs.size();

    // ---- preallocate per-segment scratch + boundary buffers (reused) --------
    std::vector<cdouble*> inbuf(G), outbuf(G), Rb(G), Sb(G), Eb0(G), Eb1(G);
    for (int g = 0; g < G; ++g) { auto& sg = segs[g]; CUDA_CHECK(cudaSetDevice(sg.dev));
      CUDA_CHECK(cudaMalloc(&inbuf[g],  sizeof(cdouble)*(size_t)sg.dIn*sg.dIn));
      CUDA_CHECK(cudaMalloc(&outbuf[g], sizeof(cdouble)*(size_t)sg.dOut*sg.dOut));
      CUDA_CHECK(cudaMalloc(&Rb[g],     sizeof(cdouble)*(size_t)sg.maxRS));
      CUDA_CHECK(cudaMalloc(&Sb[g],     sizeof(cdouble)*(size_t)sg.maxRS));
      CUDA_CHECK(cudaMalloc(&Eb0[g],    sizeof(cdouble)*(size_t)sg.maxB*sg.maxB));
      CUDA_CHECK(cudaMalloc(&Eb1[g],    sizeof(cdouble)*(size_t)sg.maxB*sg.maxB));
    }
    // every term enters segment 0 with the 1x1 identity environment; set once.
    { cdouble one = make_cuDoubleComplex(1,0); CUDA_CHECK(cudaSetDevice(segs[0].dev));
      CUDA_CHECK(cudaMemcpy(inbuf[0], &one, sizeof(cdouble), cudaMemcpyHostToDevice)); }

    const int TH = 256;
    // launch one segment's transfer (async on its GPU's default stream; no sync)
    auto segTransfer = [&](int g, const std::string& word){
      auto& sg = segs[g]; CUDA_CHECK(cudaSetDevice(sg.dev));
      cdouble* E = inbuf[g]; int pp = 0;
      for (int s = sg.s0; s < sg.s1; ++s) {
        int Dl = site[s].Dl, Dr = site[s].Dr; bool last = (s == sg.s1 - 1);
        cdouble* dst = last ? outbuf[g] : (pp ? Eb1[g] : Eb0[g]);
        char p = word.empty() ? 'I' : word[s];
        cdouble p00,p01,p10,p11; pauliMat(p, p00,p01,p10,p11);
        k_transL<<<(Dl*2*Dr+TH-1)/TH, TH>>>(E, site[s].d, Rb[g], Dl, Dr);
        k_applyP<<<(Dl*2*Dr+TH-1)/TH, TH>>>(Rb[g], Sb[g], Dl, Dr, p00,p01,p10,p11);
        k_transR<<<(Dr*Dr+TH-1)/TH, TH>>>(site[s].d, Sb[g], dst, Dl, Dr);
        E = dst; pp ^= 1;
      }
    };

    // ---- wavefront: at step t, segment g handles term (t-g) ----------------
    for (int t = 0; t < T + G - 1; ++t) {
      for (int g = 0; g < G; ++g) { int k = t - g; if (k < 0 || k >= T) continue; segTransfer(g, words[k]); }
      for (int g = 0; g < G; ++g) { int k = t - g; if (k < 0 || k >= T) continue;
        CUDA_CHECK(cudaSetDevice(segs[g].dev)); CUDA_CHECK(cudaDeviceSynchronize()); }
      for (int g = 0; g < G; ++g) { int k = t - g; if (k < 0 || k >= T) continue;
        if (g == G-1) { cdouble r; CUDA_CHECK(cudaSetDevice(segs[g].dev));
          CUDA_CHECK(cudaMemcpy(&r, outbuf[g], sizeof(cdouble), cudaMemcpyDeviceToHost));
          result[k] = std::complex<double>(r.x, r.y);
        } else { size_t sz = sizeof(cdouble)*(size_t)segs[g].dOut*segs[g].dOut;
          CUDA_CHECK(cudaMemcpyPeer(inbuf[g+1], segs[g+1].dev, outbuf[g], segs[g].dev, sz)); }
      }
    }
    for (int g = 0; g < G; ++g) { CUDA_CHECK(cudaSetDevice(segs[g].dev));
      cudaFree(inbuf[g]); cudaFree(outbuf[g]); cudaFree(Rb[g]); cudaFree(Sb[g]); cudaFree(Eb0[g]); cudaFree(Eb1[g]); }
    return result;
  }

  // Reference host implementation (O(chi^4)); kept for validation/fallback.
  std::complex<double> expectPauliHost(const std::string& paulis){
    using cd = std::complex<double>;
    auto P = [&](char p, int i, int ip)->cd{
      switch(p){ case 'I': return i==ip?cd(1,0):cd(0,0);
        case 'X': return i!=ip?cd(1,0):cd(0,0);
        case 'Y': return (i==0&&ip==1)?cd(0,-1):((i==1&&ip==0)?cd(0,1):cd(0,0));
        case 'Z': return i==ip?(i==0?cd(1,0):cd(-1,0)):cd(0,0);
        default: return i==ip?cd(1,0):cd(0,0);} };
    // E: (chiL x chiL) transfer; start 1x1 = [1]
    std::vector<cd> E(1, cd(1,0)); int dimE=1;
    for (int s=0;s<n;++s){
      int Dl=site[s].Dl, Dr=site[s].Dr;
      std::vector<cdouble> h((size_t)Dl*2*Dr);
      CUDA_CHECK(cudaSetDevice(site[s].dev));
      CUDA_CHECK(cudaMemcpy(h.data(),site[s].d,sizeof(cdouble)*h.size(),cudaMemcpyDeviceToHost));
      auto A=[&](int a,int i,int c)->cd{ cdouble z=h[(a*2+i)*Dr+c]; return cd(z.x,z.y); };
      char p = paulis.empty()? 'I' : paulis[s];
      std::vector<cd> newE((size_t)Dr*Dr, cd(0,0));
      for (int b=0;b<Dr;++b) for(int bp=0;bp<Dr;++bp){ cd acc(0,0);
        for (int a=0;a<Dl;++a) for(int ap=0;ap<Dl;++ap){ cd e=E[(size_t)a*dimE+ap]; if(e==cd(0,0))continue;
          for(int i=0;i<2;++i) for(int ip=0;ip<2;++ip){ cd pv=P(p,i,ip); if(pv==cd(0,0))continue;
            acc += std::conj(A(a,i,b)) * pv * A(ap,ip,bp) * e; } }
        newE[(size_t)b*Dr+bp]=acc; }
      E.swap(newE); dimE=Dr;
    }
    return E[0];   // 1x1
  }

  std::vector<std::complex<double>> toStatevector(){
    std::vector<std::complex<double>> psi;
    int Dr0=site[0].Dr;
    std::vector<cdouble> h((size_t)1*2*Dr0);
    CUDA_CHECK(cudaSetDevice(site[0].dev));
    CUDA_CHECK(cudaMemcpy(h.data(),site[0].d,sizeof(cdouble)*h.size(),cudaMemcpyDeviceToHost));
    int rows=2, bond=Dr0; psi.resize((size_t)rows*bond);
    for(int i=0;i<2;++i) for(int c=0;c<Dr0;++c) psi[(size_t)i*bond+c]={h[(0*2+i)*Dr0+c].x,h[(0*2+i)*Dr0+c].y};
    for(int s=1;s<n;++s){ int Dc=site[s].Dl, Dr=site[s].Dr;
      std::vector<cdouble> hs((size_t)Dc*2*Dr);
      CUDA_CHECK(cudaSetDevice(site[s].dev));
      CUDA_CHECK(cudaMemcpy(hs.data(),site[s].d,sizeof(cdouble)*hs.size(),cudaMemcpyDeviceToHost));
      std::vector<std::complex<double>> np((size_t)rows*2*Dr, 0.0);
      for(int rIdx=0;rIdx<rows;++rIdx) for(int j=0;j<2;++j) for(int rr=0;rr<Dr;++rr){
        std::complex<double> acc=0;
        for(int c=0;c<Dc;++c) acc += psi[(size_t)rIdx*bond+c]*std::complex<double>(hs[(c*2+j)*Dr+rr].x,hs[(c*2+j)*Dr+rr].y);
        np[((size_t)rIdx*2+j)*Dr+rr]=acc; }
      rows*=2; bond=Dr; psi.swap(np); }
    return psi;
  }

  // Exact MPS perfect sampling (Ferris-Vidal): returns `shots` bitstrings in
  // CUDA-Q qubit order (qubit 0 = leftmost). Site tensors are pulled to host
  // (tiny at the chi used here); precompute right environments, then sample
  // left->right from the exact conditional P(s_k | s_0..s_{k-1}). O(shots*n*chi^2).
  std::vector<std::string> sampleBits(int shots, unsigned seed){
    using cd = std::complex<double>;
    std::vector<std::vector<cd>> A(n); std::vector<int> Dl(n), Dr(n);
    for (int k=0;k<n;++k){ Dl[k]=site[k].Dl; Dr[k]=site[k].Dr;
      std::vector<cdouble> h((size_t)Dl[k]*2*Dr[k]);
      CUDA_CHECK(cudaSetDevice(site[k].dev));
      CUDA_CHECK(cudaMemcpy(h.data(), site[k].d, sizeof(cdouble)*h.size(), cudaMemcpyDeviceToHost));
      A[k].resize(h.size());
      for (size_t t=0;t<h.size();++t) A[k][t]=cd(h[t].x, h[t].y);
    }
    // right environments R[k] (Dl_k x Dl_k); R[n] = [1].
    std::vector<std::vector<cd>> R(n+1);
    R[n].assign(1, cd(1,0));
    for (int k=n-1;k>=0;--k){
      int dl=Dl[k], dr=Dr[k];
      std::vector<cd> T((size_t)dl*2*dr, cd(0,0));   // T[a,i,b'] = sum_b A[a,i,b] R[k+1][b,b']
      for (int a=0;a<dl;++a) for (int i=0;i<2;++i) for (int bp=0;bp<dr;++bp){
        cd s(0,0); for (int b=0;b<dr;++b) s += A[k][(a*2+i)*dr+b]*R[k+1][(size_t)b*dr+bp];
        T[(a*2+i)*dr+bp]=s; }
      std::vector<cd> Rk((size_t)dl*dl, cd(0,0));
      for (int a=0;a<dl;++a) for (int ap=0;ap<dl;++ap){
        cd s(0,0); for (int i=0;i<2;++i) for (int bp=0;bp<dr;++bp) s += T[(a*2+i)*dr+bp]*std::conj(A[k][(ap*2+i)*dr+bp]);
        Rk[(size_t)a*dl+ap]=s; }
      R[k].swap(Rk);
    }
    std::mt19937_64 rng(seed); std::uniform_real_distribution<double> uni(0.0,1.0);
    std::vector<std::string> out; out.reserve(shots);
    for (int sh=0; sh<shots; ++sh){
      std::vector<cd> v(1, cd(1,0));   // left vector over Dl_0 = 1
      std::string bits(n, '0');
      for (int k=0;k<n;++k){
        int dl=Dl[k], dr=Dr[k];
        std::vector<cd> w0(dr,cd(0,0)), w1(dr,cd(0,0));   // w_i[b] = sum_a v[a] A[a,i,b]
        for (int a=0;a<dl;++a){ cd va=v[a];
          for (int b=0;b<dr;++b){ w0[b]+=va*A[k][(a*2+0)*dr+b]; w1[b]+=va*A[k][(a*2+1)*dr+b]; } }
        // P(prefix,s_k=i) = sum_{b,bp} w[b] R[k+1][b,bp] conj(w[bp]), where
        // R[b,bp] = sum_tail t[b] conj(t[bp]). The conj must be on the SECOND
        // factor: MPS tensors are complex (from the SVD) even for real states.
        auto quad=[&](std::vector<cd>& w)->double{ cd s(0,0);
          for (int b=0;b<dr;++b){ cd t(0,0); for (int bp=0;bp<dr;++bp) t += R[k+1][(size_t)b*dr+bp]*std::conj(w[bp]);
            s += w[b]*t; } return s.real(); };
        double p0=quad(w0), p1=quad(w1), tot=p0+p1; if (tot<=0){ p0=p1=0.5; tot=1.0; }
        int si = (uni(rng) < p0/tot) ? 0 : 1;
        bits[k] = si ? '1' : '0';                         // MPS site order
        std::vector<cd>& ws = si ? w1 : w0;
        double nrm = std::sqrt(si ? p1 : p0); if (nrm>0) for (auto& z : ws) z/=nrm;   // renormalize (avoid underflow)
        v.swap(ws);
      }
      std::reverse(bits.begin(), bits.end());   // MPS site k = CUDA-Q qubit n-1-k -> reverse to qubit order
      out.push_back(std::move(bits));
    }
    return out;
  }
};
MGPU_SHARDED_MPS_CUH_EOF

# The heredocs above retain the historical backend for script readability, but
# the versioned package is authoritative. It contains the GPU-resident MQPU
# SVD, gate, and finite-shot sampling paths and makes a moved checkout rebuild
# exactly the backend that was tested here.
install -m 0644 "$PACKAGED_BACKEND/analytic_batch.cuh" "$BACKEND/analytic_batch.cuh"
install -m 0644 "$PACKAGED_BACKEND/dist_svd.cuh" "$BACKEND/dist_svd.cuh"
install -m 0644 "$PACKAGED_BACKEND/sharded_mps.cuh" "$BACKEND/sharded_mps.cuh"

cat > "$BACKEND/simulator_mps_dist.cu" <<'MGPU_SIMULATOR_MPS_DIST_CU_EOF'
// NVQIR wrappers around the tested custom MPS engine (sharded_mps.cuh).
//
// This source intentionally builds two plugins:
//   tensornet-mps-mgpu: the original MPS-chain sharding backend.
//   tensornet-mps-mqpu: one independent, non-sharded custom MPS per CUDA-Q
//                       MQPU worker. CUDA-Q batches Hamiltonian terms across
//                       those workers.
//
// IMPORTANT: this file compiles ONLY inside an in-tree CUDA-Q build (it needs
// nvqir/CircuitSimulator.h and cudaq/spin_op.h). It is NOT built by the local
// build.sh. Drop it into runtime/nvqir/cutensornet/ and add it to that dir's
// CMakeLists (see distributed_mps/cpp_backend/CMake_snippet.txt). Spots marked
// [VERIFY] use CUDA-Q APIs whose exact form may need a small fixup for your
// release; the underlying engine is already validated.
//
// Design: replaces cuTensorNet's lazy state with our eager explicit MPS chain.
//   applyGate  -> ShardedMPS::apply1q / applyTwoQubit (SWAP-routed)
//   observe    -> sum_k coeff_k * <P_k>  via ShardedMPS::expectPauli
//   bond dim   <- CUDAQ_MPS_MAX_BOND (same env var as stock tensornet-mps)
//
// CUDAQ_MPS_MQPU_BACKEND is defined only for the tensornet-mps-mqpu plugin.
// In that build, ensureEngine() inherits the CUDA device selected by the MQPU
// worker and passes a singleton device list to ShardedMPS. Consequently it
// initializes no NCCL communicator, does no cross-GPU MPS sharding, and makes
// no percentage-of-free-memory scratch reservation.
//
// Noise support (quantum trajectory / Monte Carlo wavefunction method):
//   - applyNoiseChannel() stochastically selects one Kraus operator per gate.
//   - Unitary-mixture channels (depolarizing, bit-flip, phase-flip, Pauli):
//     selected with given probabilities; no renormalization needed.
//   - General 1-qubit Kraus (amplitude damping): probability of each operator
//     computed from the local reduced density matrix via <X>,<Y>,<Z> on the
//     target qubit; state renormalized after selection.
//   - observe()/sample() with noise run a trajectory loop: gate history is
//     replayed from |0>^n for each trajectory, each with a fresh Kraus
//     realization. Number of trajectories = numberTrajectories if set, else
//     shots, else DEFAULT_OBSERVE_TRAJECTORIES.

#ifdef CUDAQ_MPS_MQPU_BACKEND
// Both custom plugins can be loaded into the same process. Give the MQPU build
// distinct C++ symbols so ELF interposition cannot bind its factory/vtable or
// MPS methods to the already-loaded tensornet-mps-mgpu implementation.
#define ShardedMPS ShardedMPSMQPU
#define SimulatorMPSDist SimulatorMPSMQPU
#endif

#include "sharded_mps.cuh"
#include "nvqir/CircuitSimulator.h"
#include "common/NoiseModel.h"
#include "cudaq/spin_op.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <random>

#ifdef CUDAQ_MPS_MQPU_BACKEND
#define CUDAQ_CUSTOM_MPS_BACKEND_NAME "tensornet-mps-mqpu"
#else
#define CUDAQ_CUSTOM_MPS_BACKEND_NAME "tensornet-mps-mgpu"
#endif

// Round-robin GPU assignment for single-GPU MPS mode (CUDAQ_MPS_NUM_GPUS=1).
// Each new thread that calls ensureEngine() is assigned the next available GPU
// so that parallel SubspaceVQE blocks land on different physical GPUs.
#ifndef CUDAQ_MPS_MQPU_BACKEND
static std::atomic<int> g_next_gpu_rr{0};
#endif

namespace nvqir {

class SimulatorMPSDist : public nvqir::CircuitSimulatorBase<double> {
  using Base = nvqir::CircuitSimulatorBase<double>;
  using GateApplicationTask = typename Base::GateApplicationTask;

  std::unique_ptr<ShardedMPS> mps;
  std::size_t allocated = 0;     // qubits allocated so far
  int maxBond = 64;
  double absCut = 1e-5, relCut = 1e-5;
  std::vector<int> gpuIds;

  // ---- Noise / trajectory support ------------------------------------------
  // Each gate applied during circuit execution is recorded so that the full
  // circuit can be replayed (from |0>^n) for each noisy trajectory.
  struct GateRecord {
    std::string operationName;
    std::vector<std::complex<double>> matrix;
    std::vector<std::size_t> controls;
    std::vector<std::size_t> targets;
    std::vector<double> parameters;
  };
  std::vector<GateRecord> m_gateHistory;
  bool m_recordingGates = true;   // false during trajectory replays
  std::mt19937_64 m_rng{std::random_device{}()};

  // Default trajectories when noise model is set but no explicit count given.
  static constexpr std::size_t DEFAULT_OBSERVE_TRAJECTORIES = 1000;

  // Build the engine once the qubit count is known.
  //
  // tensornet-mps-mqpu:
  //   CUDA-Q's MQPU platform selects the worker device before simulator use.
  //   Inherit that device and force a singleton MPS. This is deliberately
  //   independent of CUDAQ_MPS_NUM_GPUS.
  //
  // tensornet-mps-mgpu, CUDAQ_MPS_NUM_GPUS (default: all visible GPUs):
  //   Set to 1 to use a single GPU per circuit, enabling SubspaceVQE to run
  //   multiple blocks in parallel on different GPUs via ThreadPoolExecutor.
  //   Each new thread gets the next GPU in round-robin order so blocks on
  //   GPU 0, 1, 2, ... run concurrently without NCCL overhead.
  //   Set to N>1 to shard the MPS chain across N GPUs (original behavior).
  void ensureEngine() {
    if (mps) return;
    if (allocated < 2)
      throw std::runtime_error(CUDAQ_CUSTOM_MPS_BACKEND_NAME
                               " needs >= 2 qubits");

    gpuIds.clear();
#ifdef CUDAQ_MPS_MQPU_BACKEND
    // GPUEmulatedQPU has already called cudaSetDevice(qpu_id). Capture that
    // logical device rather than assigning by thread creation order.
    int selectedDevice = 0;
    CUDA_CHECK(cudaGetDevice(&selectedDevice));
    gpuIds.push_back(selectedDevice);
#else
    int G_total = 1;
    CUDA_CHECK(cudaGetDeviceCount(&G_total));
    const char* ng_env = std::getenv("CUDAQ_MPS_NUM_GPUS");
    int num_mps_gpus = ng_env ? std::max(1, std::atoi(ng_env)) : G_total;
    num_mps_gpus = std::min(num_mps_gpus, G_total);

    if (num_mps_gpus == 1) {
      // Single-GPU mode: assign this thread a GPU via round-robin so parallel
      // block workers land on different devices.
      thread_local static int t_gpu = -1;
      if (t_gpu < 0)
        t_gpu = g_next_gpu_rr.fetch_add(1) % G_total;
      gpuIds.push_back(t_gpu);
    } else {
      for (int i = 0; i < num_mps_gpus; ++i) gpuIds.push_back(i);
    }
#endif

    if (auto *b = std::getenv("CUDAQ_MPS_MAX_BOND")) maxBond = std::max(1, atoi(b));
    if (auto *a = std::getenv("CUDAQ_MPS_ABS_CUTOFF")) absCut = atof(a);
    if (auto *r = std::getenv("CUDAQ_MPS_RELATIVE_CUTOFF")) relCut = atof(r);
    mps = std::make_unique<ShardedMPS>((int)allocated, gpuIds, maxBond, absCut, relCut);
    mps->distributedBoundary = (gpuIds.size() > 1);
  }

  // controlled-U (1 control c, 1 target t) -> 4x4 row-major [(C*2+T)*4+(c*2+t)]
  static std::vector<std::complex<double>>
  controlledGate(const std::vector<std::complex<double>> &U) {
    std::vector<std::complex<double>> G(16, 0.0);
    for (int C=0;C<2;++C) for(int T=0;T<2;++T) for(int c=0;c<2;++c) for(int t=0;t<2;++t){
      if (C != c) continue;                       // control qubit unchanged
      std::complex<double> v = (c==0) ? (T==t ? 1.0 : 0.0) : U[T*2+t];
      G[(C*2+T)*4 + (c*2+t)] = v;
    }
    return G;
  }

  // CUDA-Q qubit index -> our site index (msb ordering, like Qpp's helper).
  int conv(std::size_t i) const { return (int)(allocated - 1 - i); }

  // ---- Internal gate application (no history recording) --------------------
  void applyGateInternal(const GateApplicationTask &task) {
    const auto &m = task.matrix;
    std::vector<std::size_t> ctr, tgt;
    for (auto i : task.controls) ctr.push_back(conv(i));
    for (auto i : task.targets)  tgt.push_back(conv(i));

    if (ctr.empty() && tgt.size() == 1) {
      std::vector<std::complex<double>> U{m[0], m[1], m[2], m[3]};
      mps->apply1q(U, (int)tgt[0]); return;
    }
    if (ctr.empty() && tgt.size() == 2) {
      mps->applyTwoQubit(m, (int)tgt[0], (int)tgt[1]); return;
    }
    if (ctr.size() == 1 && tgt.size() == 1) {
      std::vector<std::complex<double>> U{m[0], m[1], m[2], m[3]};
      mps->applyTwoQubit(controlledGate(U), (int)ctr[0], (int)tgt[0]); return;
    }
    throw std::runtime_error(
        CUDAQ_CUSTOM_MPS_BACKEND_NAME
        ": >2-qubit or multi-control gates not yet supported "
        "(decompose, or extend applyGate).");
  }

  // ---- Kraus channel application helpers -----------------------------------

  // Apply one Kraus channel to the MPS via quantum trajectory selection.
  void applyKrausChannel(const std::vector<std::size_t> &targets,
                         const cudaq::kraus_channel &ch) {
    using cd = std::complex<double>;
    if (ch.is_unitary_mixture()) {
      // Sample one unitary from the mixture with the given probabilities.
      std::discrete_distribution<int> dist(ch.probabilities.begin(),
                                           ch.probabilities.end());
      int idx = dist(m_rng);
      const auto &U = ch.unitary_ops[idx]; // std::vector<cd>, row-major
      if (targets.size() == 1) {
        mps->apply1q(U, conv(targets[0]));
      } else if (targets.size() == 2) {
        mps->applyTwoQubit(U, conv(targets[0]), conv(targets[1]));
      } else {
        throw std::runtime_error(
            CUDAQ_CUSTOM_MPS_BACKEND_NAME
            ": noise channel on >2 qubits not supported");
      }
      // Unitary preserves norm; no renormalization needed.
    } else {
      // General (non-unitary-mixture) Kraus channel.
      if (targets.size() == 1) {
        applyGeneralKraus1q(targets[0], ch.get_ops());
      } else {
        throw std::runtime_error(
            CUDAQ_CUSTOM_MPS_BACKEND_NAME
            ": general (non-unitary-mixture) Kraus channels "
            "on 2-qubit targets are not supported; use depolarization or "
            "Pauli2 channels instead.");
      }
    }
  }

  // Quantum trajectory application of a general 1-qubit Kraus channel.
  // Computes p_m = Tr(K_m†K_m · ρ_q) from the local reduced density matrix,
  // samples m, applies K_m, and renormalizes the MPS.
  void applyGeneralKraus1q(std::size_t cudaq_qubit,
                            const std::vector<cudaq::kraus_op> &ops) {
    using cd = std::complex<double>;
    const int site = conv(cudaq_qubit);

    // Build single-qubit Pauli words for the target qubit.
    std::string wZ(mps->n, 'I'); wZ[site] = 'Z';

    // <Z> always needed for diagonal rho elements.
    double Iz = mps->expectPauli(wZ).real();
    double rho00 = (1.0 + Iz) / 2.0;
    double rho11 = (1.0 - Iz) / 2.0;

    // Check if any K†K has off-diagonal elements (needs <X>, <Y> too).
    bool needOffDiag = false;
    for (const auto &op : ops) {
      const auto &d = op.data;
      cd KdK01 = std::conj(d[0])*d[1] + std::conj(d[2])*d[3];
      if (std::abs(KdK01) > 1e-10) { needOffDiag = true; break; }
    }
    cd rho10{0.0, 0.0};
    if (needOffDiag) {
      std::string wX(mps->n, 'I'); wX[site] = 'X';
      std::string wY(mps->n, 'I'); wY[site] = 'Y';
      double Ix = mps->expectPauli(wX).real();
      double Iy = mps->expectPauli(wY).real();
      // ρ_q = (I + Ix*X + Iy*Y + Iz*Z) / 2
      // ρ[1][0] = (Ix + i*Iy) / 2  (ket=0, bra=1 convention)
      rho10 = cd(Ix, Iy) / 2.0;
    }

    // Compute p_m = Tr(K_m†K_m · ρ_q) for each Kraus op.
    std::vector<double> probs;
    probs.reserve(ops.size());
    for (const auto &op : ops) {
      const auto &d = op.data;
      // K†K diagonal elements
      cd KdK00 = std::conj(d[0])*d[0] + std::conj(d[2])*d[2];
      cd KdK11 = std::conj(d[1])*d[1] + std::conj(d[3])*d[3];
      double p = KdK00.real()*rho00 + KdK11.real()*rho11;
      if (needOffDiag) {
        cd KdK01 = std::conj(d[0])*d[1] + std::conj(d[2])*d[3];
        // 2*Re(K†K[0][1] * ρ[1][0])  (off-diagonal contribution)
        p += 2.0 * (KdK01 * rho10).real();
      }
      probs.push_back(std::max(0.0, p));
    }

    // Normalize (completeness: sum should be 1 up to numerical drift).
    double total = std::accumulate(probs.begin(), probs.end(), 0.0);
    if (total > 1e-15)
      for (auto &p : probs) p /= total;
    else
      std::fill(probs.begin(), probs.end(), 1.0 / probs.size()); // fallback

    // Sample Kraus operator index.
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    int idx = dist(m_rng);

    // Apply selected Kraus operator.
    const auto &d = ops[idx].data;
    std::vector<cd> K{cd(d[0]), cd(d[1]), cd(d[2]), cd(d[3])};
    mps->apply1q(K, site);

    // Renormalize state by 1/sqrt(p_idx).
    double nrm = std::sqrt(probs[idx]);
    if (nrm > 1e-15) {
      cd s = 1.0 / nrm;
      std::vector<cd> scaleOp{s, 0.0, 0.0, s};   // diagonal scaling matrix
      mps->apply1q(scaleOp, site);
    }
  }

  // ---- Trajectory replay ---------------------------------------------------
  // Re-execute the saved gate history from |0>^n, applying noise after each
  // gate. Used by observe() and sample() for multi-trajectory averaging.
  // Must be called with m_recordingGates = false and mps already resetZero().
  void replayCircuitWithNoise(const std::vector<GateRecord> &history,
                              cudaq::ExecutionContext *ctx) {
    for (const auto &g : history) {
      GateApplicationTask task(g.operationName, g.matrix, g.controls,
                               g.targets, g.parameters);
      applyGateInternal(task);
      // Manually invoke noise channel lookup (mirrors base class flushGateQueue).
      if (ctx && ctx->noiseModel && !ctx->noiseModel->empty()) {
        auto channels = ctx->noiseModel->get_channels(
            g.operationName, g.targets, g.controls, g.parameters);
        for (const auto &ch : channels)
          applyKrausChannel(g.targets, ch);
      }
    }
  }

  // ---- Pauli word construction for observe ---------------------------------
  struct PauliTermData {
    std::vector<std::string> words;
    std::vector<std::complex<double>> coeffs;
    std::vector<std::string> termIds;
  };

  PauliTermData buildPauliTermData(const cudaq::spin_op &op) const {
    PauliTermData pd;
    const int nq = mps->n;
    for (const auto &term : op) {
      std::string word = term.get_pauli_word(nq);
      // Gates route CUDA-Q qubit q to MPS site conv(q)=n-1-q, so reverse.
      std::reverse(word.begin(), word.end());
      pd.words.push_back(std::move(word));
      pd.coeffs.push_back(term.evaluate_coefficient());
      pd.termIds.push_back(term.get_term_id());
    }
    return pd;
  }

public:
  SimulatorMPSDist() = default;

  // Bring both base addQubitsToState overloads into scope (we only specialize
  // the (count, ptr) one) to avoid a partial-override error.
  using nvqir::CircuitSimulatorBase<double>::addQubitsToState;

  // ---- required CircuitSimulatorBase overrides ----
  void addQubitToState() override { addQubitsToState(1); }

  void addQubitsToState(std::size_t count, const void * = nullptr) override {
    if (mps) throw std::runtime_error(
        CUDAQ_CUSTOM_MPS_BACKEND_NAME
        ": adding qubits after gates is not supported");
    allocated += count;
  }

  void deallocateStateImpl() override {
    mps.reset(); allocated = 0;
    m_gateHistory.clear(); m_recordingGates = true;
  }

  void setToZeroState() override {
    if (mps) mps->resetZero();
    // Clear history: a new circuit is being set up from |0>.
    if (m_recordingGates) m_gateHistory.clear();
  }

  // Apply gate and record to history for later trajectory replay.
  void applyGate(const GateApplicationTask &task) override {
    ensureEngine();
    applyGateInternal(task);
    if (m_recordingGates)
      m_gateHistory.push_back({
          task.operationName,
          std::vector<std::complex<double>>(task.matrix.begin(), task.matrix.end()),
          task.controls, task.targets,
          std::vector<double>(task.parameters.begin(), task.parameters.end())});
  }

  // ---- Noise channel application ------------------------------------------
  // Called by the base class gate loop after each gate when a noise model is
  // active. Stochastically applies one Kraus operator from each matching
  // channel to the current MPS state.
  void applyNoiseChannel(const std::string_view gateName,
                         const std::vector<std::size_t> &controls,
                         const std::vector<std::size_t> &targets,
                         const std::vector<double> &params) override {
    auto *ctx = cudaq::getExecutionContext();
    if (!ctx || !ctx->noiseModel || ctx->noiseModel->empty()) return;

    auto channels = ctx->noiseModel->get_channels(
        std::string(gateName), targets, controls, params);
    for (const auto &ch : channels)
      applyKrausChannel(targets, ch);
  }

  // ---- Advertise analytic observe (handled even with noise via trajectories)
  bool canHandleObserve() override { return true; }

  // ---- observe() -----------------------------------------------------------
  // 1. No noise, no shots  → exact analytic GPU expectation (fastest).
  // 2. No noise, shots > 0 → shot noise: sample bitstrings from |psi|^2,
  //    estimate each Z/I Pauli term by parity average (mimics standard CUDA-Q
  //    shot-based observe). X/Y terms fall back to analytic.
  // 3. Noise model set     → multi-trajectory loop (quantum Monte Carlo).
  cudaq::observe_result observe(const cudaq::spin_op &op) override {
    ensureEngine();
    auto *ctx = cudaq::getExecutionContext();
    const bool hasNoise = ctx && ctx->noiseModel && !ctx->noiseModel->empty();
    // The C++ async/parallel observe API uses -1 for analytic execution. Since
    // ExecutionContext stores shots as size_t, that sentinel arrives here as
    // SIZE_MAX and must not be interpreted as an enormous shot request.
    const bool finiteShots =
        ctx && ctx->shots > 0 &&
        ctx->shots != std::numeric_limits<std::size_t>::max();
    const bool useShots = !hasNoise && finiteShots;

    auto pd = buildPauliTermData(op);

    static const bool useHost = []{
      const char *e = std::getenv("CUDAQ_MPS_EXPECT_HOST");
      return e && atoi(e) != 0;
    }();

    auto computeExpVals = [&]() -> std::vector<std::complex<double>> {
      if (useHost) {
        std::vector<std::complex<double>> ev(pd.words.size());
        for (size_t k = 0; k < pd.words.size(); ++k)
          ev[k] = mps->expectPauliHost(pd.words[k]);
        return ev;
      }
      return mps->expectPauliBatch(pd.words);
    };

    // Helper: build and return an observe_result from per-term expectation values.
    auto makeResult = [&](const std::vector<std::complex<double>> &ev)
        -> cudaq::observe_result {
      std::complex<double> total = 0.0;
      std::vector<cudaq::ExecutionResult> results;
      for (size_t k = 0; k < pd.words.size(); ++k) {
        std::complex<double> contrib = pd.coeffs[k] * ev[k];
        total += contrib;
        // Per-term raw data stores <P_k>, not c_k<P_k>. CUDA-Q uses the term
        // ID to reapply c_k when an async result is serialized/reconstructed.
        results.emplace_back(
            cudaq::ExecutionResult({}, pd.termIds[k], ev[k].real()));
      }
      cudaq::sample_result data(total.real(), results);
      return cudaq::observe_result(total.real(), op, data);
    };

    // --- Path 1: exact analytic (no noise, no shots) ---
    if (!hasNoise && !useShots)
      return makeResult(computeExpVals());

    // --- Path 2: shot noise (no noise model, shots > 0) ---
    // Sample `shots` bitstrings from |psi|^2. For Z/I-only Pauli terms,
    // estimate <P> = mean parity over shots — this is the same statistical
    // noise standard CUDA-Q produces with shots_count > 0. X/Y terms are
    // computed analytically (protein-folding Hamiltonians are Z-only).
    if (useShots) {
      const int nq = mps->n;
      int nshots = ctx->shots;
      auto bitstrings = mps->sampleBits(nshots, sampleSeed++);

      std::vector<std::complex<double>> ev(pd.words.size());
      for (size_t k = 0; k < pd.words.size(); ++k) {
        const auto &word = pd.words[k];  // MPS site order

        bool zOnly = true;
        for (char c : word) if (c != 'I' && c != 'Z') { zOnly = false; break; }

        if (zOnly) {
          // bs is CUDA-Q qubit order: bs[q] is qubit q.
          // word[s] is MPS site s = CUDA-Q qubit nq-1-s.
          double sum = 0.0;
          for (const auto &bs : bitstrings) {
            double parity = 1.0;
            for (int s = 0; s < nq; ++s)
              if (word[s] == 'Z')
                parity *= (bs[nq - 1 - s] == '0') ? 1.0 : -1.0;
            sum += parity;
          }
          ev[k] = sum / nshots;
        } else {
          // X or Y present — fall back to exact analytic for this term.
          ev[k] = mps->expectPauli(word);
        }
      }
      return makeResult(ev);
    }

    // --- Path 3: noisy trajectory loop ---
    std::size_t numTraj = DEFAULT_OBSERVE_TRAJECTORIES;
    if (ctx->numberTrajectories.has_value())
      numTraj = ctx->numberTrajectories.value();
    else if (finiteShots)
      numTraj = ctx->shots;

    auto savedHistory = m_gateHistory;
    m_recordingGates = false;

    std::vector<std::complex<double>> termExpVals(pd.words.size(), 0.0);
    for (std::size_t traj = 0; traj < numTraj; ++traj) {
      mps->resetZero();
      replayCircuitWithNoise(savedHistory, ctx);
      auto ev = computeExpVals();
      for (size_t k = 0; k < pd.words.size(); ++k)
        termExpVals[k] += ev[k] / static_cast<double>(numTraj);
    }

    m_recordingGates = true;
    mps->resetZero();
    for (const auto &g : savedHistory) {
      GateApplicationTask task(g.operationName, g.matrix, g.controls,
                               g.targets, g.parameters);
      applyGateInternal(task);
    }

    return makeResult(termExpVals);
  }

  unsigned sampleSeed = 1234567u;

  bool measureQubit(const std::size_t) override {
    throw std::runtime_error(CUDAQ_CUSTOM_MPS_BACKEND_NAME
                             ": mid-circuit measureQubit not "
                             "implemented; use observe() or sample().");
  }
  void resetQubit(const std::size_t) override {
    throw std::runtime_error(CUDAQ_CUSTOM_MPS_BACKEND_NAME
                             ": resetQubit not yet implemented.");
  }

  // ---- sample() ------------------------------------------------------------
  // Without noise: exact MPS perfect sampling from |psi|^2.
  // With noise: one trajectory per shot — each shot re-runs the circuit from
  // |0> with an independent Kraus realization before sampling one bitstring.
  cudaq::ExecutionResult sample(const std::vector<std::size_t> &qubits,
                                const int shots,
                                bool includeSequentialData = true) override {
    ensureEngine();
    auto *ctx = cudaq::getExecutionContext();
    const bool hasNoise = ctx && ctx->noiseModel && !ctx->noiseModel->empty();
    int nshots = shots > 0 ? shots : 1000;

    if (!hasNoise) {
      // Fast exact-sampling path (unchanged from before).
      std::vector<std::string> bs = mps->sampleBits(nshots, sampleSeed++);
      cudaq::CountsDictionary counts;
      std::string key; key.reserve(qubits.size());
      for (const auto &full : bs) {
        key.clear();
        for (auto q : qubits) key.push_back(full[(int)q]);
        counts[key]++;
      }
      return cudaq::ExecutionResult(counts);
    }

    // --- Noisy path: one trajectory per shot ---
    auto savedHistory = m_gateHistory;
    m_recordingGates = false;

    cudaq::CountsDictionary counts;
    std::string key; key.reserve(qubits.size());
    for (int sh = 0; sh < nshots; ++sh) {
      mps->resetZero();
      replayCircuitWithNoise(savedHistory, ctx);
      auto bs = mps->sampleBits(1, sampleSeed++);   // one bitstring per trajectory
      key.clear();
      for (auto q : qubits) key.push_back(bs[0][(int)q]);
      if (includeSequentialData)
        counts[key]++;
      else
        counts[key]++;
    }

    m_recordingGates = true;
    // Restore deterministic final state (noise-free).
    mps->resetZero();
    for (const auto &g : savedHistory) {
      GateApplicationTask task(g.operationName, g.matrix, g.controls,
                               g.targets, g.parameters);
      applyGateInternal(task);
    }

    return cudaq::ExecutionResult(counts);
  }

  // Lift the base class's 63-qubit limit. The base computes a "state dimension"
  // of 2^n and throws at n>=64 (overflow). An MPS never materializes 2^n, and
  // this value is only used for FLOP/memory accounting, so return a
  // non-overflowing placeholder for large n -- enabling proteins >63 qubits.
  std::size_t calculateStateDim(const std::size_t numQubits) override {
    return numQubits < 64 ? (1ULL << numQubits) : numQubits;
  }

  QubitOrdering getQubitOrdering() const override { return QubitOrdering::msb; }
  std::string name() const override { return CUDAQ_CUSTOM_MPS_BACKEND_NAME; }

  CircuitSimulator *clone() override {
    thread_local static auto sim = std::make_unique<SimulatorMPSDist>();
    return sim.get();
  }
};

} // namespace nvqir

#ifdef CUDAQ_MPS_MQPU_BACKEND
/// Register the singleton-device custom MPS under the MQPU backend name.
NVQIR_REGISTER_SIMULATOR(nvqir::SimulatorMPSDist, tensornet_mps_mqpu)
#else
/// Register the original sharded custom MPS backend.
NVQIR_REGISTER_SIMULATOR(nvqir::SimulatorMPSDist, tensornet_mps_mgpu)
#endif

#undef CUDAQ_CUSTOM_MPS_BACKEND_NAME
#ifdef CUDAQ_MPS_MQPU_BACKEND
#undef SimulatorMPSDist
#undef ShardedMPS
#endif
MGPU_SIMULATOR_MPS_DIST_CU_EOF

# Keep the wrapper synchronized too: its finite-shot observe path evaluates
# diagonal Hamiltonian parities on the GPU and returns only reduced results.
install -m 0644 "$PACKAGED_BACKEND/simulator_mps_dist.cu" \
  "$BACKEND/simulator_mps_dist.cu"

cat > "$BACKEND/tensornet-mps-mgpu.yml" <<'MGPU_TENSORNET-MPS-MGPU_YML_EOF'
# ============================================================================ #
# Target config for the multi-GPU memory-pooled MPS backend.                   #
# Drop into runtime/nvqir/cutensornet/ alongside tensornet-mps.yml.            #
# ============================================================================ #

name: tensornet-mps-mgpu
description: "Multi-GPU memory-pooled matrix product state simulator (sharded chain + distributed truncated SVD)"
gpu-requirements: true

target-arguments:
  - key: option
    required: false
    type: option-flags
    help-string: "Comma-separated options. Supported: 'fp64' (default)."

configuration-matrix:
  - name: multi-gpu-fp64
    option-flags: [fp64]
    default: true
    config:
      nvqir-simulation-backend: tensornet-mps-mgpu
      preprocessor-defines: ["-D CUDAQ_SIMULATION_SCALAR_FP64"]
MGPU_TENSORNET-MPS-MGPU_YML_EOF

cat > "$BACKEND/tensornet-mps-mqpu.yml" <<'MQPU_TENSORNET-MPS_YML_EOF'
# ============================================================================ #
# Copyright (c) 2022 - 2026 NVIDIA Corporation & Affiliates.                   #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

name: tensornet-mps-mqpu
description: "Block-first MQPU execution with strong prepared-state MPS Hamiltonian batching inside disjoint GPU groups."
gpu-requirements: true

config:
  # CUDA-Q schedules independent blocks onto logical QPUs first. Each selected
  # QPU then batches its full block Hamiltonian inside a disjoint GPU group.
  nvqir-simulation-backend: tensornet-mps-mqpu
  preprocessor-defines: ["-D CUDAQ_SIMULATION_SCALAR_FP64"]
  platform-library: mqpu
MQPU_TENSORNET-MPS_YML_EOF

cat > "$BACKEND/tensornet-mps-mqpu-shots.yml" <<'MQPU_SHOTS_YML_EOF'
name: tensornet-mps-mqpu-shots
description: "Block-first MQPU execution with fixed-budget shared-distribution shot sharding inside disjoint GPU groups."
gpu-requirements: true

config:
  nvqir-simulation-backend: tensornet-mps-mqpu-shots
  preprocessor-defines: ["-D CUDAQ_SIMULATION_SCALAR_FP64"]
  platform-library: mqpu
MQPU_SHOTS_YML_EOF

cat > "$BACKEND/tensornet-mps-mqpu-hamiltonian.yml" <<'MQPU_HAMILTONIAN_YML_EOF'
name: tensornet-mps-mqpu-hamiltonian
description: "Block-first MQPU execution with finite-shot Hamiltonian-term batching inside disjoint GPU groups."
gpu-requirements: true

config:
  nvqir-simulation-backend: tensornet-mps-mqpu-hamiltonian
  preprocessor-defines: ["-D CUDAQ_SIMULATION_SCALAR_FP64"]
  platform-library: mqpu
MQPU_HAMILTONIAN_YML_EOF

cat > "$BACKEND/tensornet-mps-mqpu-replay.yml" <<'MQPU_REPLAY_YML_EOF'
name: tensornet-mps-mqpu-replay
description: "Persistent per-GPU streamed MPS ansatz replay with Hamiltonian-term batching."
gpu-requirements: true

config:
  nvqir-simulation-backend: tensornet-mps-mqpu-replay
  preprocessor-defines: ["-D CUDAQ_SIMULATION_SCALAR_FP64"]
MQPU_REPLAY_YML_EOF

cat > "$BACKEND/tensornet-mps-mqpu-strong.yml" <<'MQPU_STRONG_YML_EOF'
name: tensornet-mps-mqpu-strong
description: "Persistent MPS replicas with pipelined independent Hamiltonian-term sampling."
gpu-requirements: true

config:
  nvqir-simulation-backend: tensornet-mps-mqpu-strong
  preprocessor-defines: ["-D CUDAQ_SIMULATION_SCALAR_FP64"]
MQPU_STRONG_YML_EOF


# ---- 3. patch CMakeLists to build the backend and install the MQPU target ----
python3 - "$BACKEND/CMakeLists.txt" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
marker = "nvqir_create_cutn_plugin(tensornet-mps TRUE ${BASE_TENSOR_BACKEND_SRS} simulator_mps_fp64_register.cpp)"
if marker not in src:
    print("   ERROR: expected CMake marker not found", file=sys.stderr); sys.exit(1)
changed = False
if "nvqir_create_cutn_plugin(tensornet-mps-mgpu TRUE simulator_mps_dist.cu)" not in src:
    patch = marker + "\n" + "\n".join([
      "  # --- custom MPS backends (added by setup_local_cudaq.sh) ---",
      "  if (NOT DEFINED NCCL_ROOT AND DEFINED ENV{NCCL_ROOT})",
      "    set(NCCL_ROOT $ENV{NCCL_ROOT})",
      "  endif()",
      "  nvqir_create_cutn_plugin(tensornet-mps-mgpu TRUE simulator_mps_dist.cu)",
      "  target_include_directories(nvqir-tensornet-mps-mgpu PRIVATE ${CMAKE_SOURCE_DIR}/runtime ${NCCL_ROOT}/include)",
      "  target_link_libraries(nvqir-tensornet-mps-mgpu PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)",
      "  nvqir_create_cutn_plugin(tensornet-mps-mqpu FALSE simulator_mps_dist.cu)",
      "  target_compile_definitions(nvqir-tensornet-mps-mqpu PRIVATE CUDAQ_MPS_MQPU_BACKEND=1 CUDAQ_MPS_MQPU_STRONG_PIPELINE=1)",
      "  target_include_directories(nvqir-tensornet-mps-mqpu PRIVATE ${CMAKE_SOURCE_DIR}/runtime ${NCCL_ROOT}/include)",
      "  target_link_libraries(nvqir-tensornet-mps-mqpu PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)",
      "  nvqir_create_cutn_plugin(tensornet-mps-mqpu-replay FALSE simulator_mps_dist.cu)",
      "  target_compile_definitions(nvqir-tensornet-mps-mqpu-replay PRIVATE CUDAQ_MPS_MQPU_BACKEND=1 CUDAQ_MPS_MQPU_REPLAY_BACKEND=1)",
      "  target_include_directories(nvqir-tensornet-mps-mqpu-replay PRIVATE ${CMAKE_SOURCE_DIR}/runtime ${NCCL_ROOT}/include)",
      "  target_link_libraries(nvqir-tensornet-mps-mqpu-replay PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)",
      "  nvqir_create_cutn_plugin(tensornet-mps-mqpu-strong FALSE simulator_mps_dist.cu)",
      "  target_compile_definitions(nvqir-tensornet-mps-mqpu-strong PRIVATE CUDAQ_MPS_MQPU_BACKEND=1 CUDAQ_MPS_MQPU_STRONG_BACKEND=1)",
      "  target_include_directories(nvqir-tensornet-mps-mqpu-strong PRIVATE ${CMAKE_SOURCE_DIR}/runtime ${NCCL_ROOT}/include)",
      "  target_link_libraries(nvqir-tensornet-mps-mqpu-strong PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)",
    ])
    src = src.replace(marker, patch, 1)
    changed = True
if "add_target_config(tensornet-mps-mqpu)" not in src:
    target_patch = marker + "\n" + "\n".join([
      "  # Persistent custom MPS Hamiltonian-batching targets.",
      "  add_target_config(tensornet-mps-mqpu)",
      "  add_target_config(tensornet-mps-mqpu-replay)",
      "  add_target_config(tensornet-mps-mqpu-strong)",
    ])
    src = src.replace(marker, target_patch, 1)
    changed = True
mqpu_plugin = "  nvqir_create_cutn_plugin(tensornet-mps-mqpu FALSE simulator_mps_dist.cu)"
if mqpu_plugin not in src:
    mgpu_link = "  target_link_libraries(nvqir-tensornet-mps-mgpu PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)"
    if mgpu_link not in src:
        print("   ERROR: expected custom MPS link marker not found", file=sys.stderr); sys.exit(1)
    src = src.replace(mgpu_link, mgpu_link + "\n" + "\n".join([
      mqpu_plugin,
      "  target_compile_definitions(nvqir-tensornet-mps-mqpu PRIVATE CUDAQ_MPS_MQPU_BACKEND=1 CUDAQ_MPS_MQPU_STRONG_PIPELINE=1)",
      "  target_include_directories(nvqir-tensornet-mps-mqpu PRIVATE ${CMAKE_SOURCE_DIR}/runtime ${NCCL_ROOT}/include)",
      "  target_link_libraries(nvqir-tensornet-mps-mqpu PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)",
    ]), 1)
    changed = True
replay_plugin = "  nvqir_create_cutn_plugin(tensornet-mps-mqpu-replay FALSE simulator_mps_dist.cu)"
strong_plugin = "  nvqir_create_cutn_plugin(tensornet-mps-mqpu-strong FALSE simulator_mps_dist.cu)"
if replay_plugin not in src or strong_plugin not in src:
    mqpu_link = "  target_link_libraries(nvqir-tensornet-mps-mqpu PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)"
    if mqpu_link not in src:
        print("   ERROR: expected MQPU link marker not found", file=sys.stderr); sys.exit(1)
    additions = []
    if replay_plugin not in src:
        additions += [
          replay_plugin,
          "  target_compile_definitions(nvqir-tensornet-mps-mqpu-replay PRIVATE CUDAQ_MPS_MQPU_BACKEND=1 CUDAQ_MPS_MQPU_REPLAY_BACKEND=1)",
          "  target_include_directories(nvqir-tensornet-mps-mqpu-replay PRIVATE ${CMAKE_SOURCE_DIR}/runtime ${NCCL_ROOT}/include)",
          "  target_link_libraries(nvqir-tensornet-mps-mqpu-replay PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)",
        ]
    if strong_plugin not in src:
        additions += [
          strong_plugin,
          "  target_compile_definitions(nvqir-tensornet-mps-mqpu-strong PRIVATE CUDAQ_MPS_MQPU_BACKEND=1 CUDAQ_MPS_MQPU_STRONG_BACKEND=1)",
          "  target_include_directories(nvqir-tensornet-mps-mqpu-strong PRIVATE ${CMAKE_SOURCE_DIR}/runtime ${NCCL_ROOT}/include)",
          "  target_link_libraries(nvqir-tensornet-mps-mqpu-strong PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)",
        ]
    src = src.replace(mqpu_link, mqpu_link + "\n" + "\n".join(additions), 1)
    changed = True
variant_plugins = {
    "tensornet-mps-mqpu-shots": "CUDAQ_MPS_MQPU_SHOTS_BACKEND=1",
    "tensornet-mps-mqpu-hamiltonian":
        "CUDAQ_MPS_MQPU_HAMILTONIAN_BACKEND=1",
}
mqpu_link = "  target_link_libraries(nvqir-tensornet-mps-mqpu PRIVATE CUDA::cublas CUDA::cusolver ${NCCL_ROOT}/lib/libnccl.so)"
for target, variant_definition in variant_plugins.items():
    plugin = f"  nvqir_create_cutn_plugin({target} FALSE simulator_mps_dist.cu)"
    if plugin not in src:
        if mqpu_link not in src:
            print("   ERROR: expected MQPU link marker not found", file=sys.stderr)
            sys.exit(1)
        additions = "\n".join([
            plugin,
            f"  target_compile_definitions(nvqir-{target} PRIVATE CUDAQ_MPS_MQPU_BACKEND=1 {variant_definition} CUDAQ_MPS_MQPU_STRONG_PIPELINE=1)",
            f"  target_include_directories(nvqir-{target} PRIVATE ${{CMAKE_SOURCE_DIR}}/runtime ${{NCCL_ROOT}}/include)",
            f"  target_link_libraries(nvqir-{target} PRIVATE CUDA::cublas CUDA::cusolver ${{NCCL_ROOT}}/lib/libnccl.so)",
        ])
        src = src.replace(mqpu_link, mqpu_link + "\n" + additions, 1)
        changed = True
for target in (
    "tensornet-mps-mqpu-shots",
    "tensornet-mps-mqpu-hamiltonian",
    "tensornet-mps-mqpu-replay",
    "tensornet-mps-mqpu-strong",
):
    config = f"  add_target_config({target})"
    if config not in src:
        base_config = "  add_target_config(tensornet-mps-mqpu)"
        if base_config not in src:
            print("   ERROR: expected MQPU target-config marker not found", file=sys.stderr); sys.exit(1)
        src = src.replace(base_config, base_config + "\n" + config, 1)
        changed = True
legacy_mqpu_definition = (
    "  target_compile_definitions(nvqir-tensornet-mps-mqpu PRIVATE "
    "CUDAQ_MPS_MQPU_BACKEND=1)"
)
strong_mqpu_definition = (
    "  target_compile_definitions(nvqir-tensornet-mps-mqpu PRIVATE "
    "CUDAQ_MPS_MQPU_BACKEND=1 CUDAQ_MPS_MQPU_STRONG_PIPELINE=1)"
)
if legacy_mqpu_definition in src:
    src = src.replace(legacy_mqpu_definition, strong_mqpu_definition, 1)
    changed = True
if src.count(strong_mqpu_definition) != 1:
    print("   ERROR: standard MQPU target is missing the strong-pipeline definition", file=sys.stderr)
    sys.exit(1)
open(path, "w").write(src)
print("   patched CMakeLists.txt" if changed else "   CMakeLists already patched")
PYEOF

# ---- 3a. preserve MQPU-selected device in the stock cuTensorNet simulator ---
# CUDA-Q 0.14.2 resets every non-MPI simulator instance to CUDA device 0 in its
# constructor. Under the MQPU platform this makes the QPU-1 thread create its
# cuTensorNet handle and scratch memory on QPU 0, then execute on QPU 1. Preserve
# the current CUDA device selected by GPUEmulatedQPU instead.
python3 - "$BACKEND/simulator_cutensornet.inc" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = """  // we assume that the processes are mapped to nodes in contiguous chunks
  const int deviceId =
      cudaq::mpi::is_initialized() ? cudaq::mpi::rank() % numDevices : 0;
  HANDLE_CUDA_ERROR(cudaSetDevice(deviceId));"""
new = """  // MPI ranks are mapped to devices in contiguous chunks. Outside MPI, retain
  // the device selected by the platform. This is required by the MQPU
  // platform, whose worker thread calls cudaSetDevice(qpu_id) before lazily
  // constructing its thread-local simulator.
  int deviceId{0};
  const bool mqpuOwnsDevice = std::getenv("CUDAQ_MQPU_NGPUS") != nullptr;
  if (cudaq::mpi::is_initialized() && !mqpuOwnsDevice)
    deviceId = cudaq::mpi::rank() % numDevices;
  else
    HANDLE_CUDA_ERROR(cudaGetDevice(&deviceId));
  HANDLE_CUDA_ERROR(cudaSetDevice(deviceId));"""
if new in src:
    print("   simulator_cutensornet.inc already MQPU-device-aware")
elif old in src:
    open(path, "w").write(src.replace(old, new, 1))
    print("   patched simulator_cutensornet.inc (preserve MQPU device)")
else:
    print("   ERROR: expected cuTensorNet device-selection code not found",
          file=sys.stderr)
    sys.exit(1)
PYEOF

# ---- 3aa. handle identity-only MQPU Hamiltonian partitions safely -----------
# The MPS tensor-network operator constructor assumes at least one non-identity
# degree. Hamiltonian batching can legitimately assign a constant identity term
# by itself to a worker, so return that known expectation without contracting.
python3 - "$BACKEND/simulator_cutensornet.inc" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
anchor = """  assert(cudaq::spin_op::canonicalize(ham) == ham);
  LOG_API_TIME();
  prepareQubitTensorState();"""
replacement = """  assert(cudaq::spin_op::canonicalize(ham) == ham);
  LOG_API_TIME();
  // A Hamiltonian-batching worker can receive an identity-only partition.
  // TensorNetworkSpinOp derives its network extent from non-identity degrees,
  // so constructing it for that partition dereferences an empty degree list.
  // The expectation of an identity-only operator is just its coefficient sum
  // and does not require a tensor-network contraction.
  bool identityOnly = true;
  std::complex<double> identityExpectation = 0.0;
  std::vector<cudaq::ExecutionResult> identityResults;
  identityResults.reserve(ham.num_terms());
  for (const auto &term : ham) {
    if (!term.is_identity()) {
      identityOnly = false;
      break;
    }
    const auto coefficient = term.evaluate_coefficient();
    identityExpectation += coefficient;
    identityResults.emplace_back(cudaq::ExecutionResult(
        {}, term.get_term_id(), coefficient.real()));
  }
  if (identityOnly) {
    cudaq::sample_result perTermData(identityExpectation.real(),
                                     identityResults);
    return cudaq::observe_result(identityExpectation.real(), ham, perTermData);
  }

  prepareQubitTensorState();"""
if replacement in src:
    print("   simulator_cutensornet.inc already handles identity-only observe")
elif anchor in src:
    open(path, "w").write(src.replace(anchor, replacement, 1))
    print("   patched simulator_cutensornet.inc (identity-only observe)")
else:
    print("   ERROR: expected cuTensorNet observe entry not found",
          file=sys.stderr)
    sys.exit(1)
PYEOF

# ---- 3ab. select the MQPU device before lazy simulator construction ---------
python3 - "$SRC/runtime/cudaq/platform/mqpu/custatevec/GPUEmulatedQPU.cpp" <<'PYEOF'
import re, sys
path = sys.argv[1]
src = open(path).read()
anchor = """    CUDAQ_INFO("MultiQPUPlatform::configureExecutionContext QPU {}", qpu_id);
    if (noiseModel)"""
replacement = """    CUDAQ_INFO("MultiQPUPlatform::configureExecutionContext QPU {}", qpu_id);
    // The execution manager constructs its thread-local simulator here, before
    // launchKernel. Select the QPU device before that lazy construction.
    cudaSetDevice(qpu_id);
    if (noiseModel)"""
already_patched = re.search(
    r"configureExecutionContext\(.*?cudaSetDevice\(qpu_id\);.*?if \(noiseModel\)",
    src,
    flags=re.DOTALL,
)
if already_patched:
    print("   GPUEmulatedQPU.cpp already selects device during configuration")
elif anchor in src:
    open(path, "w").write(src.replace(anchor, replacement, 1))
    print("   patched GPUEmulatedQPU.cpp (early MQPU device selection)")
else:
    print("   ERROR: expected MQPU configuration code not found", file=sys.stderr)
    sys.exit(1)
PYEOF

# ---- 3ac. normalize analytic shots for Python parallel observe ---------------
python3 - "$SRC/python/cudaq/runtime/observe.py" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = """    if execution != None:
        return observe_parallel(kernel,
                                spin_operator,
                                execution,
                                *args,
                                shots_count=shots_count,
                                noise_model=noise_model)"""
new = """    if execution != None:
        # Python uses 0 for analytic observe; C++ parallel observe uses -1.
        parallel_shots = shots_count if shots_count > 0 else -1
        return observe_parallel(kernel,
                                spin_operator,
                                execution,
                                *args,
                                shots_count=parallel_shots,
                                noise_model=noise_model)"""
if "parallel_shots = shots_count if shots_count > 0 else -1" in src:
    print("   python observe.py already normalizes parallel analytic shots")
elif old in src:
    open(path, "w").write(src.replace(old, new, 1))
    print("   patched observe.py (parallel analytic shots: 0 -> -1)")
else:
    print("   ERROR: expected Python parallel-observe code not found",
          file=sys.stderr)
    sys.exit(1)
PYEOF

# ---- 3ac. aggregate MQPU ObserveResult values, not raw-data sentinels --------
python3 - "$SRC/runtime/cudaq/algorithms/observe.h" <<'PYEOF'
import sys
path = sys.argv[1]
src = open(path).read()
old = """    result += incomingData.expectation();
    data += incomingData;"""
new = """    // Direct-observe simulators such as cuTensorNet MPS need the
    // precomputed ObserveResult value; raw data may have no global register.
    result += res.expectation();
    data += incomingData;"""
if "result += res.expectation();" in src:
    print("   observe.h already aggregates ObserveResult expectations")
elif old in src:
    open(path, "w").write(src.replace(old, new, 1))
    print("   patched observe.h (correct MQPU direct-observe aggregation)")
else:
    print("   ERROR: expected MQPU aggregation code not found", file=sys.stderr)
    sys.exit(1)
PYEOF

# ---- 3b. fix const_iterator symbol localization (so `import cudaq` works) ----
# conda's default CXXFLAGS inject -fvisibility-inlines-hidden. That makes the
# inline members of sum_op<matrix_handler>::const_iterator HIDDEN in TUs that
# implicitly instantiate them (e.g. super_op.cpp); the linker's weak-merge then
# localizes the symbol in libcudaq-operator.so, so the python bindings
# (_quakeDialects) fail at import with an undefined-symbol error. Override the
# flag for the operator library and mark the iterator types default-visible.
python3 - "$SRC/runtime/cudaq/operators/CMakeLists.txt" "$SRC/runtime/cudaq/operators.h" <<'PYEOF'
import sys
cml, hdr = sys.argv[1], sys.argv[2]
s = open(cml).read()
if "-fno-visibility-inlines-hidden" not in s:
    anchor = '-Wno-ctad-maybe-unsupported")'
    if anchor in s:
        s = s.replace(anchor, '-Wno-ctad-maybe-unsupported -fno-visibility-inlines-hidden")', 1)
        open(cml, "w").write(s); print("   patched operators/CMakeLists.txt (inlines-hidden override)")
    else:
        print("   ERROR: CXX_FLAGS anchor not found in operators/CMakeLists.txt", file=sys.stderr); sys.exit(1)
else:
    print("   operators/CMakeLists.txt already patched")
h = open(hdr).read()
if 'struct const_iterator {' in h and '__attribute__((visibility("default"))) const_iterator' not in h:
    h = h.replace('struct const_iterator {',
                  'struct __attribute__((visibility("default"))) const_iterator {')
    open(hdr, "w").write(h); print("   patched operators.h (const_iterator default visibility)")
else:
    print("   operators.h already patched / pattern absent")
PYEOF

# ---- 4. install prefixes + dependency locations -----------------------------
export CUDAQ_INSTALL_PREFIX="$LOCAL/cudaq"   # our build always installs here
export CUDAQ_BUILD_TESTS=FALSE
mkdir -p "$CUDAQ_INSTALL_PREFIX"

if [ "$PREBUILT" = 1 ]; then
  # Container: reuse the image's LLVM + cuQuantum + cuTensor (don't rebuild).
  export LLVM_INSTALL_PREFIX="${LLVM_INSTALL_PREFIX:-$LLVM_PREBUILT}"
  : "${CUQUANTUM_INSTALL_PREFIX:=${CUQUANTUM_INSTALL_PREFIX:-/opt/nvidia/cuquantum}}"
  : "${CUTENSOR_INSTALL_PREFIX:=${CUTENSOR_INSTALL_PREFIX:-/opt/nvidia/cutensor}}"
  if [ ! -d "$CUQUANTUM_INSTALL_PREFIX" ]; then
    [ -d "$SITE/cuquantum" ] \
      && CUQUANTUM_INSTALL_PREFIX="$SITE/cuquantum" \
      || CUQUANTUM_INSTALL_PREFIX="$LOCAL/cuquantum"
  fi
  if [ ! -d "$CUTENSOR_INSTALL_PREFIX" ]; then
    [ -d "$SITE/cutensor" ] \
      && CUTENSOR_INSTALL_PREFIX="$SITE/cutensor" \
      || CUTENSOR_INSTALL_PREFIX="$LOCAL/cutensor"
  fi
  export CUQUANTUM_INSTALL_PREFIX CUTENSOR_INSTALL_PREFIX
else
  # Bare metal: build everything into $LOCAL.
  export LLVM_INSTALL_PREFIX="$LOCAL/llvm"
  export PYBIND11_INSTALL_PREFIX="$LOCAL/pybind11" BLAS_INSTALL_PREFIX="$LOCAL/blas"
  export ZLIB_INSTALL_PREFIX="$LOCAL/zlib" OPENSSL_INSTALL_PREFIX="$LOCAL/ssl"
  export CURL_INSTALL_PREFIX="$LOCAL/curl" AWS_INSTALL_PREFIX="$LOCAL/aws" QRMI_INSTALL_PREFIX="$LOCAL/qrmi"
  if [ -z "${CUQUANTUM_INSTALL_PREFIX:-}" ] ||
     [ ! -d "$CUQUANTUM_INSTALL_PREFIX" ]; then
    [ -d "$SITE/cuquantum" ] \
      && CUQUANTUM_INSTALL_PREFIX="$SITE/cuquantum" \
      || CUQUANTUM_INSTALL_PREFIX="$LOCAL/cuquantum"
  fi
  if [ -z "${CUTENSOR_INSTALL_PREFIX:-}" ] ||
     [ ! -d "$CUTENSOR_INSTALL_PREFIX" ]; then
    [ -d "$SITE/cutensor" ] \
      && CUTENSOR_INSTALL_PREFIX="$SITE/cutensor" \
      || CUTENSOR_INSTALL_PREFIX="$LOCAL/cutensor"
  fi
  export CUQUANTUM_INSTALL_PREFIX CUTENSOR_INSTALL_PREFIX
  mkdir -p "$LLVM_INSTALL_PREFIX" "$PYBIND11_INSTALL_PREFIX" "$BLAS_INSTALL_PREFIX" \
           "$ZLIB_INSTALL_PREFIX" "$OPENSSL_INSTALL_PREFIX" "$CURL_INSTALL_PREFIX" \
           "$AWS_INSTALL_PREFIX" "$QRMI_INSTALL_PREFIX"
fi

# Installed CMake/pkg-config metadata and helper scripts can also retain the
# old server's absolute paths. Reuse portable libraries, but force a clean
# local reinstall for a component whose metadata points at another checkout or
# another cudaq-env. This check matters when the whole project was copied.
installed_component_is_relocated() { # remaining arguments are metadata files
  "$PY" - "$LOCAL" "$SRC" "${LLVM_SOURCE:-}" "${CONDA_PREFIX:-}" "$@" <<'PYEOF'
import os
import sys

allowed = [os.path.realpath(path) for path in sys.argv[1:5] if path]
markers = ("/cudaq_local", "/cuda-quantum-src", "/.llvm-project", "/envs/cudaq-env")
for filename in sys.argv[5:]:
    if not os.path.isfile(filename):
        continue
    try:
        with open(filename, "rb") as stream:
            content = stream.read()
        if b"\0" in content:
            continue
        for line in content.decode("utf-8", errors="ignore").splitlines():
            if any(marker in line for marker in markers) and not any(
                path in line for path in allowed
            ):
                print(f"   stale metadata: {filename}: {line.strip()}")
                raise SystemExit(0)
    except OSError:
        continue
raise SystemExit(1)
PYEOF
}

if [ "$PREBUILT" = 0 ]; then
  if installed_component_is_relocated \
       "$ZLIB_INSTALL_PREFIX/lib/pkgconfig/zlib.pc" \
       "$ZLIB_INSTALL_PREFIX/lib/pkgconfig/minizip.pc" \
       "$ZLIB_INSTALL_PREFIX/lib/libminizip.la"; then
    echo ">> relocated zlib/minizip install detected; rebuilding locally ..."
    rm -rf "$ZLIB_INSTALL_PREFIX"
  fi
  if installed_component_is_relocated \
       "$OPENSSL_INSTALL_PREFIX/lib/pkgconfig/libssl.pc" \
       "$OPENSSL_INSTALL_PREFIX/lib64/pkgconfig/libssl.pc" \
       "$OPENSSL_INSTALL_PREFIX/bin/c_rehash"; then
    echo ">> relocated OpenSSL install detected; rebuilding locally ..."
    rm -rf "$OPENSSL_INSTALL_PREFIX"
  fi
  if installed_component_is_relocated \
       "$CURL_INSTALL_PREFIX/bin/curl-config" \
       "$CURL_INSTALL_PREFIX/lib/pkgconfig/libcurl.pc"; then
    echo ">> relocated Curl install detected; rebuilding locally ..."
    rm -rf "$CURL_INSTALL_PREFIX"
  fi
  if installed_component_is_relocated \
       "$AWS_INSTALL_PREFIX/lib/cmake/AWSSDK/platformDeps.cmake"; then
    echo ">> relocated AWS SDK install detected; rebuilding locally ..."
    rm -rf "$AWS_INSTALL_PREFIX"
  fi
  if installed_component_is_relocated \
       "$LLVM_INSTALL_PREFIX/lib/cmake/llvm/LLVMConfig.cmake" \
       "$LLVM_INSTALL_PREFIX/lib/cmake/mlir/MLIRConfig.cmake" \
       "$LLVM_INSTALL_PREFIX/bin/llvm-lit"; then
    echo ">> relocated LLVM install detected; rebuilding locally ..."
    rm -rf "$LLVM_INSTALL_PREFIX" "$LLVM_SOURCE/$LLVM_BUILD_FOLDER"
  fi
fi
if installed_component_is_relocated \
     "$CUDAQ_INSTALL_PREFIX/build_config.xml" \
     "$CUDAQ_INSTALL_PREFIX/bin/nvq++" \
     "$CUDAQ_INSTALL_PREFIX/lib/pkgconfig/fmt.pc" \
     "$CUDAQ_INSTALL_PREFIX/include/nvqpp/nvqpp_config.h"; then
  echo ">> relocated CUDA-Q install detected; reinstalling locally ..."
  rm -rf "$CUDAQ_INSTALL_PREFIX"
  mkdir -p "$CUDAQ_INSTALL_PREFIX"
fi

# NCCL for our backend (include/nccl.h + lib/libnccl.so). Find it; else pip-install.
export NCCL_ROOT="$LOCAL/nccl"; mkdir -p "$NCCL_ROOT/include" "$NCCL_ROOT/lib"
_link_nccl() {  # $1 = a prefix containing include/nccl.h + lib/libnccl.so*
  [ -e "$1/include/nccl.h" ] || return 1
  ln -sf "$1/include/nccl.h" "$NCCL_ROOT/include/nccl.h"
  for so in "$1"/lib/libnccl.so*; do [ -e "$so" ] && ln -sf "$so" "$NCCL_ROOT/lib/$(basename "$so")"; done
  [ -e "$NCCL_ROOT/lib/libnccl.so" ] || { v="$(ls "$NCCL_ROOT"/lib/libnccl.so.* 2>/dev/null|head -1)"; [ -n "$v" ] && ln -sf "$v" "$NCCL_ROOT/lib/libnccl.so"; }
  [ -e "$NCCL_ROOT/lib/libnccl.so" ]
}
_link_nccl "$SITE/nvidia/nccl" || _link_nccl /usr/local/cuda || _link_nccl /usr || {
  echo ">> NCCL not found; installing a private copy under cudaq_local ..."
  "$PY" -m pip install -q --no-cache-dir --target "$LOCAL/python-deps" \
    nvidia-nccl-cu12 2>/dev/null || true
  _link_nccl "$LOCAL/python-deps/nvidia/nccl" ||
    echo ">> WARNING: NCCL still missing; place it under $NCCL_ROOT."
}
export CMAKE_PREFIX_PATH="${CONDA_PREFIX:-}:$NCCL_ROOT:${PYBIND11_INSTALL_PREFIX:-}:${ZLIB_INSTALL_PREFIX:-}:${OPENSSL_INSTALL_PREFIX:-}:${CURL_INSTALL_PREFIX:-}:${BLAS_INSTALL_PREFIX:-}:${CMAKE_PREFIX_PATH:-}"

# ---- 5. build CUDA-Q + our backend ------------------------------------------
cd "$SRC"
# A copied or moved project may contain a CMake cache whose absolute source,
# install, and NCCL paths still point at the old checkout.  Reusing it silently
# installs or links against that other tree.  The build directory is generated
# state owned by this setup script, so discard it before configuring locally.
if [ -f "$SRC/build/CMakeCache.txt" ] &&
   { ! grep -Fqx "CMAKE_HOME_DIRECTORY:INTERNAL=$SRC" "$SRC/build/CMakeCache.txt" ||
     ! grep -Fqx "CMAKE_INSTALL_PREFIX:PATH=$CUDAQ_INSTALL_PREFIX" "$SRC/build/CMakeCache.txt" ||
     ! grep -Fqx "NCCL_ROOT:UNINITIALIZED=$NCCL_ROOT" "$SRC/build/CMakeCache.txt"; }; then
  echo ">> stale/relocated CUDA-Q CMake cache detected; reconfiguring locally ..."
  rm -rf "$SRC/build"
fi
if [ "$PREBUILT" = 1 ]; then
  echo ">> PREBUILT mode: skipping install_prerequisites (using container LLVM/cuQuantum)."
else
  LLVM_BUILD_DIR="$LLVM_SOURCE/$LLVM_BUILD_FOLDER"
  LLVM_CACHE="$LLVM_BUILD_DIR/CMakeCache.txt"
  LOCAL_NINJA="$(command -v ninja)"
  # A project copied from another server can contain its former LLVM build.
  # Detect every important absolute path before allowing CMake to reuse it.
  if [ -f "$LLVM_CACHE" ] &&
     { ! grep -Fqx "CMAKE_HOME_DIRECTORY:INTERNAL=$LLVM_SOURCE/llvm" "$LLVM_CACHE" ||
       ! grep -Fqx "CMAKE_INSTALL_PREFIX:PATH=$LLVM_INSTALL_PREFIX" "$LLVM_CACHE" ||
       ! grep -Eq "^CMAKE_MAKE_PROGRAM:(FILEPATH|INTERNAL)=${LOCAL_NINJA//\//\\/}$" "$LLVM_CACHE"; }; then
    echo ">> stale/relocated LLVM CMake cache detected; reconfiguring locally ..."
    # LLVM_BUILD_DIR is fixed above to cudaq_local/llvm-project-src/build;
    # source and installed artifacts are intentionally preserved.
    rm -rf "$LLVM_BUILD_DIR"
  fi
  echo ">> building prerequisites (LLVM etc.) -> $LOCAL  (long; ~1-3h) ..."
  # -m builds only dependencies whose install prefixes were explicitly set
  # above. CMake and Ninja were bootstrapped before -m because upstream skips
  # its toolchain section in this mode. The patched helper fails on other
  # missing host tools instead of invoking a system package manager.
  bash scripts/install_prerequisites.sh -m
fi
echo ">> building CUDA-Q + persistent MPS Hamiltonian-batching targets -> $CUDAQ_INSTALL_PREFIX ..."
bash scripts/build_cudaq.sh

# Record the installed acceleration feature and exact library hashes.
"$PY" - "$CUDAQ_INSTALL_PREFIX" "$PACKAGED_BACKEND" <<'PYMANIFEST'
import hashlib, json, sys
from pathlib import Path
root, source=map(Path,sys.argv[1:])
files=('analytic_batch.cuh','dist_svd.cuh','sharded_mps.cuh','simulator_mps_dist.cu')
libraries=sorted((root/'lib').glob('libnvqir-tensornet-mps-m*.so'))
manifest={'feature':'analytic-pauli-prefix-v1',
          'sources':{p:hashlib.sha256((source/p).read_bytes()).hexdigest() for p in files},
          'libraries':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in libraries}}
(root/'analytic_backend_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
PYMANIFEST

# ---- 6. package-level MQPU smoke test ---------------------------------------
# Exercise every requested logical QPU after a rebuild and compare explicitly
# assigned Hamiltonian pieces with CUDA-Q's parallel.thread aggregate. This test
# is reusable and has no dependency on a consuming application.
if [ "${CUDAQ_SKIP_GPU_TEST:-0}" = 1 ]; then
  echo ">> CUDAQ_SKIP_GPU_TEST=1; skipping package-level GPU smoke test."
elif [ "$MQPU_TEST_QPUS" = 0 ]; then
  echo ">> no visible GPUs detected; build completed without the package-level GPU smoke test."
else
  echo ">> validating tensornet-mps-mqpu on physical GPUs $MQPU_TEST_GPUS ..."
  unset CUDAQ_MPS_HBATCH_GROUPS
  CUDA_VISIBLE_DEVICES="$MQPU_TEST_GPUS" \
  CUDAQ_MQPU_NGPUS=1 \
  CUDAQ_MPS_HBATCH_NGPUS="$MQPU_TEST_QPUS" \
  PYTHONPATH="$CUDAQ_INSTALL_PREFIX:${PYTHONPATH:-}" \
  LD_LIBRARY_PATH="$CUDAQ_INSTALL_PREFIX/lib:$NCCL_ROOT/lib:${CONDA_PREFIX:-/usr/lib}/lib:${LD_LIBRARY_PATH:-}" \
  "$PY" - <<'PYEOF'
import math
import os
import cudaq

visible_devices = [
    item.strip()
    for item in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if item.strip()
]
expected_qpus = len(visible_devices)
assert cudaq.num_available_gpus() == expected_qpus

kernel, theta = cudaq.make_kernel(float)
q = kernel.qalloc(2)
kernel.ry(theta, q[0])
kernel.x(q[1])
kernel.cx(q[0], q[1])

paulis = (
    cudaq.spin.i(0),
    cudaq.spin.z(0),
    cudaq.spin.z(1),
    cudaq.spin.x(0) * cudaq.spin.x(1),
    cudaq.spin.y(0) * cudaq.spin.y(1),
    cudaq.spin.z(0) * cudaq.spin.z(1),
    cudaq.spin.x(1),
)
hamiltonian = 0.11 * paulis[0]
for index, pauli in enumerate(paulis[1:], start=1):
    hamiltonian += (0.11 + 0.03 * index) * pauli
angle = 0.37
results = {}
for backend in (
    "tensornet-mps-mqpu-shots",
    "tensornet-mps-mqpu-hamiltonian",
    "tensornet-mps-mqpu",
    "tensornet-mps-mqpu-replay",
    "tensornet-mps-mqpu-strong",
):
    cudaq.set_target(backend)
    target = cudaq.get_target()
    assert target.name == backend
    assert target.num_qpus() == 1
    results[backend] = cudaq.observe(
        kernel, hamiltonian, angle
    ).expectation()
reference = results["tensornet-mps-mqpu-shots"]
assert all(abs(value - reference) < 1.0e-10 for value in results.values())

# Exercise the corrected path itself: all I/Z terms must share one sampled
# computational-basis distribution, with the fixed total shot budget sharded
# across the configured physical helpers.
diagonal = (
    0.17 * cudaq.spin.i(0)
    + 0.23 * cudaq.spin.z(0)
    - 0.31 * cudaq.spin.z(1)
    + 0.19 * cudaq.spin.z(0) * cudaq.spin.z(1)
)
for backend in (
    "tensornet-mps-mqpu-shots",
    "tensornet-mps-mqpu-hamiltonian",
):
    cudaq.set_target(backend)
    sampled_diagonal = cudaq.observe(
        kernel, diagonal, angle, shots_count=4096
    ).expectation()
    assert math.isfinite(sampled_diagonal)
    sample_counts = cudaq.sample(kernel, angle, shots_count=4096)
    assert sum(int(count) for count in sample_counts.values()) == 4096
print(
    f"   verified {len(results)} persistent backends on "
    f"{expected_qpus} visible GPU(s); expectations match; "
    "shots and Hamiltonian modes passed"
)
PYEOF
fi

cat <<EOF

============================================================================
Done. Installed under: $LOCAL
  CUDA-Q:   $CUDAQ_INSTALL_PREFIX
  shots:       $CUDAQ_INSTALL_PREFIX/lib/libnvqir-tensornet-mps-mqpu-shots.so
  Hamiltonian: $CUDAQ_INSTALL_PREFIX/lib/libnvqir-tensornet-mps-mqpu-hamiltonian.so
  targets:     $CUDAQ_INSTALL_PREFIX/targets/tensornet-mps-mqpu-{shots,hamiltonian}.yml

The package is application-independent. A consuming process selects devices
before importing cudaq, for example:
  export CUDA_VISIBLE_DEVICES=${MQPU_TEST_GPUS:-0}
  export VQE_CUDAQ_TARGET=tensornet-mps-mqpu-shots
  export CUDAQ_MQPU_NGPUS=1
  export CUDAQ_MPS_HBATCH_NGPUS=$([ "$MQPU_TEST_QPUS" -gt 0 ] && echo "$MQPU_TEST_QPUS" || echo 1)
============================================================================
EOF
