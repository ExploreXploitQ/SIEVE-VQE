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
legacy_payload = """\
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
"""
# Current block-first/persistent-term-pipeline package. Keeping it in this script
# makes setup_local_cudaq.sh sufficient when copied into a future project.
payload = """\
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
Xz9fP18/Xz+/4+f/A5pwepgA4AEA
"""
# Corrected package: shared computational-basis measurements for every I/Z
# Hamiltonian term, plus fixed-total-shot sharding over persistent GPU workers.
# Keep the historical payload above only so older installer provenance remains
# inspectable; this is the authoritative self-contained payload.
corrected_payload = """\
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
"""
payload = corrected_payload

bundle_path = os.path.join(
    os.path.dirname(destination), "custom_backend_bundle.tar.gz.b64"
)
if os.path.isfile(bundle_path):
    with open(bundle_path, encoding="ascii") as bundle:
        payload = bundle.read()

expected = {
    "dist_svd.cuh":
        "aba925435a29ed8dbc39624dd552389dd43823f6e5d8662e4be6ff4818920fb5",
    "sharded_mps.cuh":
        "196ebdefd6186fe904754122e03ee3f151e1f98868b75ca3b6424b8dcb51367e",
    "simulator_mps_dist.cu":
        "f1a87a9b7e9ab5f92b809307a9fedbef130c7fc84c4fcaf68ce74b5fd820e5bc",
}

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

for backend_source in dist_svd.cuh sharded_mps.cuh simulator_mps_dist.cu; do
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
