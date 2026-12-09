#!/usr/bin/env bash
set -euo pipefail

# Build, verify, code-sign, and optionally install or package StenelHelper.app.
#
# All build and release artifacts are strictly created inside `.noindex` directories
# (`build.noindex/` and `dist.noindex/`) so Spotlight and Alfred never index transient bundles.
#
# Usage:
#   build-app.sh [--install] [--install-dir <dir>] [--release-tarball]
#                [--sign-id <id>] [--deploy-target <14.2|host|ver>]

resolve_script_dir() {
    local src="${BASH_SOURCE[0]}"
    while [[ -L "${src}" ]]; do
        local dir
        dir="$(cd -P "$(dirname "${src}")" && pwd)"
        src="$(readlink "${src}")"
        [[ "${src}" != /* ]] && src="${dir}/${src}"
    done
    cd -P "$(dirname "${src}")" && pwd
}

SCRIPT_DIR="$(resolve_script_dir)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"

DO_INSTALL=0
DO_TARBALL=0
INSTALL_DIR="${HOME}/.config/emacs/var/stenel.noindex"
SIGN_ID_ARG=""
DEPLOY_TARGET_ARG="${STENEL_DEPLOY_TARGET:-14.2}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --install                 Atomically install StenelHelper.app into ${INSTALL_DIR}
  --install-dir <dir>       Install directory (implies --install; default: ~/.config/emacs/var/stenel.noindex)
  --release-tarball         Package dist.noindex/stenel-helper-v<VER>-arm64-macos.tar.gz + .sha256
  --sign-id <identity>      Code-signing identity or 40-hex SHA-1 (overrides STENEL_CODESIGN_ID)
  --deploy-target <ver>     macOS deployment target (default: 14.2; 'host' uses current major.0; min 14.2)
  -h, --help                Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --install)
            DO_INSTALL=1
            shift
            ;;
        --install-dir)
            if [[ $# -lt 2 ]]; then
                echo "error: --install-dir requires a path argument" >&2
                exit 2
            fi
            DO_INSTALL=1
            INSTALL_DIR="$2"
            shift 2
            ;;
        --release-tarball)
            DO_TARBALL=1
            shift
            ;;
        --sign-id)
            if [[ $# -lt 2 ]]; then
                echo "error: --sign-id requires an argument" >&2
                exit 2
            fi
            SIGN_ID_ARG="$2"
            shift 2
            ;;
        --deploy-target)
            if [[ $# -lt 2 ]]; then
                echo "error: --deploy-target requires an argument" >&2
                exit 2
            fi
            DEPLOY_TARGET_ARG="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]] || [[ "$(uname -m)" != "arm64" ]]; then
    echo "error: StenelHelper build requires macOS Apple Silicon (arm64)" >&2
    exit 1
fi

resolve_version() {
    if [[ -f "${REPO_ROOT}/VERSION" ]]; then
        tr -d '[:space:]' < "${REPO_ROOT}/VERSION"
        return 0
    fi
    if [[ -f "${REPO_ROOT}/Cargo.toml" ]]; then
        local ver
        ver="$(awk -F'"' '/^version[[:space:]]*=[[:space:]]*"/ { print $2; exit }' "${REPO_ROOT}/Cargo.toml")"
        if [[ -n "${ver}" ]]; then
            printf '%s\n' "${ver}"
            return 0
        fi
    fi
    printf '%s\n' "0.3.0"
}

resolve_deploy_target() {
    local requested="$1"
    if [[ "${requested}" == "host" ]]; then
        local host_ver major
        host_ver="$(sw_vers -productVersion)"
        major="${host_ver%%.*}"
        if [[ "${major}" -lt 15 ]]; then
            printf '%s\n' "14.2"
        else
            printf '%s.0\n' "${major}"
        fi
        return 0
    fi
    # Enforce minimum macOS 14.2 (Core Audio Process Tap API requirement)
    local maj min
    maj="${requested%%.*}"
    min="${requested#*.}"
    min="${min%%.*}"
    [[ "${min}" == "${requested}" ]] && min=0
    if [[ "${maj}" -lt 14 ]] || { [[ "${maj}" -eq 14 ]] && [[ "${min}" -lt 2 ]]; }; then
        echo "error: minimum supported macOS deployment target is 14.2 (got ${requested})" >&2
        exit 1
    fi
    printf '%s\n' "${requested}"
}

detect_codesign_identity() {
    if [[ -n "${SIGN_ID_ARG}" ]]; then
        printf '%s\n' "${SIGN_ID_ARG}"
        return 0
    fi
    if [[ -n "${STENEL_CODESIGN_ID:-}" ]]; then
        printf '%s\n' "${STENEL_CODESIGN_ID}"
        return 0
    fi
    local sha1
    sha1="$(security find-identity -v -p codesigning 2>/dev/null \
        | awk '/Stenel Local Sign(er|ing)/ { print $2; exit }' || true)"
    if [[ "${sha1}" =~ ^[0-9A-Fa-f]{40}$ ]]; then
        printf '%s\n' "${sha1}"
        return 0
    fi
    printf '%s\n' "-"
}

VERSION="$(resolve_version)"
DEPLOY_TARGET="$(resolve_deploy_target "${DEPLOY_TARGET_ARG}")"
SIGN_ID="$(detect_codesign_identity)"

HEADER_PATH="${REPO_ROOT}/include/stenel_core.h"
INFO_PLIST_IN="${REPO_ROOT}/bundle/Info.plist.in"
MAKE_ICON_PY="${REPO_ROOT}/bundle/make-icon.py"
RUST_STATICLIB="${REPO_ROOT}/target/release/libstenel_core.a"

SHERPA_STATIC_LIBS=(
    sherpa-onnx-c-api
    sherpa-onnx-core
    kaldi-native-fbank-core
    kissfft-float
    sherpa-onnx-kaldifst-core
    sherpa-onnx-fstfar
    sherpa-onnx-fst
    kaldi-decoder-core
    kaldi-native-io-core
    kaldi-hmm-gmm-core
    ssentencepiece_core
    utf8proc
    onnxruntime
)

has_all_sherpa_archives() {
    local lib_dir="$1"
    local lib
    for lib in "${SHERPA_STATIC_LIBS[@]}"; do
        [[ -f "${lib_dir}/lib${lib}.a" ]] || return 1
    done
    return 0
}

# Resolve sherpa-onnx static archive directory:
#   1. SHERPA_ONNX_VENDOR_DIR
#   2. <repo>/vendor/sherpa-onnx
#   3. ../v1/helper/vendor/sherpa-onnx
SHERPA_VENDOR_RESOLVED=""
if [[ -n "${SHERPA_ONNX_VENDOR_DIR:-}" ]]; then
    SHERPA_VENDOR_RESOLVED="${SHERPA_ONNX_VENDOR_DIR}"
elif has_all_sherpa_archives "${REPO_ROOT}/vendor/sherpa-onnx/lib"; then
    SHERPA_VENDOR_RESOLVED="${REPO_ROOT}/vendor/sherpa-onnx"
elif has_all_sherpa_archives "${CODE_ROOT}/v1/helper/vendor/sherpa-onnx/lib"; then
    SHERPA_VENDOR_RESOLVED="${CODE_ROOT}/v1/helper/vendor/sherpa-onnx"
else
    SHERPA_VENDOR_RESOLVED="${REPO_ROOT}/vendor/sherpa-onnx"
fi
SHERPA_LIB_DIR="${SHERPA_VENDOR_RESOLVED}/lib"

if [[ ! -f "${HEADER_PATH}" ]]; then
    echo "error: missing C ABI header at ${HEADER_PATH}" >&2
    exit 1
fi
if [[ ! -f "${INFO_PLIST_IN}" ]]; then
    echo "error: missing Info.plist.in template at ${INFO_PLIST_IN}" >&2
    exit 1
fi
if ! has_all_sherpa_archives "${SHERPA_LIB_DIR}"; then
    for lib in "${SHERPA_STATIC_LIBS[@]}"; do
        if [[ ! -f "${SHERPA_LIB_DIR}/lib${lib}.a" ]]; then
            echo "error: missing sherpa-onnx static archive ${SHERPA_LIB_DIR}/lib${lib}.a" >&2
        fi
    done
    echo "hint: run scripts/fetch-sherpa-onnx.sh or set SHERPA_ONNX_VENDOR_DIR" >&2
    exit 1
fi

BUILD_DIR="${REPO_ROOT}/build.noindex"
DIST_DIR="${REPO_ROOT}/dist.noindex"
APP_DIR="${BUILD_DIR}/StenelHelper.app"
CONTENTS_DIR="${APP_DIR}/Contents"
MACOS_DIR="${CONTENTS_DIR}/MacOS"
RESOURCES_DIR="${CONTENTS_DIR}/Resources"
BIN_PATH="${MACOS_DIR}/stenel-helper"

echo "==> Version: ${VERSION} | Target: arm64-apple-macosx${DEPLOY_TARGET} | Sign: ${SIGN_ID}"
echo "==> Using sherpa-onnx static libraries from: ${SHERPA_LIB_DIR}"

echo "==> [1/5] Building Rust staticlib (release)..."
(
    cd "${REPO_ROOT}"
    export MACOSX_DEPLOYMENT_TARGET="${DEPLOY_TARGET}"
    export SHERPA_ONNX_VENDOR_DIR="${SHERPA_VENDOR_RESOLVED}"
    export RUSTFLAGS="--remap-path-prefix=${HOME}=/build --remap-path-prefix=${REPO_ROOT}=/src ${RUSTFLAGS:-}"
    cargo build --release
)

if [[ ! -f "${RUST_STATICLIB}" ]]; then
    echo "error: expected Rust staticlib not found at ${RUST_STATICLIB}" >&2
    exit 1
fi

echo "==> [2/5] Assembling ${APP_DIR}..."
mkdir -p "${BUILD_DIR}"
rm -rf "${APP_DIR}"
mkdir -p "${MACOS_DIR}" "${RESOURCES_DIR}"

sed \
    -e "s/@VERSION@/${VERSION}/g" \
    -e "s/@BUILD_VERSION@/${VERSION}/g" \
    -e "s/@MIN_MACOS_VERSION@/${DEPLOY_TARGET}/g" \
    "${INFO_PLIST_IN}" > "${CONTENTS_DIR}/Info.plist"

if [[ -f "${REPO_ROOT}/bundle/AppIcon.icns" ]]; then
    cp "${REPO_ROOT}/bundle/AppIcon.icns" "${RESOURCES_DIR}/AppIcon.icns"
elif [[ -f "${MAKE_ICON_PY}" ]]; then
    python3 "${MAKE_ICON_PY}" --output "${RESOURCES_DIR}/AppIcon.icns"
fi

# Bundle the local MLX Qwen3-ASR sidecar (pure Python scout script, no dylib, no new .app).
# `src/mlx_asr.rs` resolves it as <Helper.app>/Contents/Resources/stenel-mlx-asr.py first.
MLX_SIDECAR_SCRIPT="${REPO_ROOT}/scripts/stenel-mlx-asr.py"
if [[ -f "${MLX_SIDECAR_SCRIPT}" ]]; then
    cp "${MLX_SIDECAR_SCRIPT}" "${RESOURCES_DIR}/stenel-mlx-asr.py"
    chmod 0755 "${RESOURCES_DIR}/stenel-mlx-asr.py"
    echo "==> Bundled MLX sidecar: Contents/Resources/stenel-mlx-asr.py"
else
    echo "note: ${MLX_SIDECAR_SCRIPT} not found; local MLX ASR stays unavailable in this build."
fi

echo "==> [3/5] Compiling & linking Swift 6 shell with Rust staticlib & sherpa-onnx..."
SHERPA_LINK_FLAGS=(-L"${SHERPA_LIB_DIR}")
for lib in "${SHERPA_STATIC_LIBS[@]}"; do
    SHERPA_LINK_FLAGS+=("-l${lib}")
done

swiftc -O \
    -swift-version 6 \
    -target "arm64-apple-macosx${DEPLOY_TARGET}" \
    -file-prefix-map "${REPO_ROOT}=/src" \
    -import-objc-header "${HEADER_PATH}" \
    "${REPO_ROOT}"/swift/*.swift \
    "${RUST_STATICLIB}" \
    "${SHERPA_LINK_FLAGS[@]}" \
    -lc++ \
    -Xlinker -dead_strip \
    -framework AppKit \
    -framework CoreAudio \
    -framework AudioToolbox \
    -framework AVFoundation \
    -framework CoreFoundation \
    -framework Foundation \
    -framework Security \
    -framework SystemConfiguration \
    -liconv \
    -lresolv \
    -o "${BIN_PATH}"

strip -x "${BIN_PATH}"

echo "==> [4/5] Verifying zero non-system dylib dependencies..."
NON_SYSTEM_DYLIBS="$(otool -L "${BIN_PATH}" | tail -n +2 | awk '{print $1}' | grep -vE '^(/System/Library/|/usr/lib/)' || true)"
if [[ -n "${NON_SYSTEM_DYLIBS}" ]]; then
    echo "error: unexpected non-system dylib dependencies in ${BIN_PATH}:" >&2
    echo "${NON_SYSTEM_DYLIBS}" >&2
    exit 1
fi

echo "==> [5/5] Code-signing bundle (identity: ${SIGN_ID})..."
# Never pass --options runtime so local Keychain / ad-hoc TCC attribution stays intact.
codesign --force --deep -s "${SIGN_ID}" "${APP_DIR}"
codesign --verify --deep --strict "${APP_DIR}"

echo "Built and signed: ${APP_DIR}"
if [[ "${SIGN_ID}" == "-" ]]; then
    echo "note: signed ad-hoc (-); run scripts/setup-codesign.sh to create a stable local Keychain certificate."
fi

if [[ "${DO_INSTALL}" -eq 1 ]]; then
    echo "==> Installing atomically into ${INSTALL_DIR}..."
    mkdir -p "${INSTALL_DIR}"
    STAGE_DIR="${INSTALL_DIR}/.staging-$$.noindex"
    STAGE_APP="${STAGE_DIR}/StenelHelper.app"
    FINAL_APP="${INSTALL_DIR}/StenelHelper.app"
    OLD_MOVED=0
    SWAP_DONE=0

    cleanup_install_stage() {
        if [[ "${SWAP_DONE}" -eq 0 ]] && [[ "${OLD_MOVED}" -eq 1 ]] && [[ -d "${STAGE_DIR}/old-app" ]]; then
            rm -rf "${FINAL_APP}" || true
            mv "${STAGE_DIR}/old-app" "${FINAL_APP}" || true
        fi
        rm -rf "${STAGE_DIR}"
    }
    trap cleanup_install_stage EXIT

    rm -rf "${STAGE_DIR}"
    mkdir -p "${STAGE_DIR}"
    # ditto guarantees a fresh inode on the target volume (safe even across filesystems).
    ditto "${APP_DIR}" "${STAGE_APP}"
    codesign --verify --deep --strict "${STAGE_APP}"

    if [[ -e "${FINAL_APP}" ]]; then
        mv "${FINAL_APP}" "${STAGE_DIR}/old-app"
        OLD_MOVED=1
    fi
    mv "${STAGE_APP}" "${FINAL_APP}"
    printf '%s\n' "${VERSION}" > "${STAGE_DIR}/VERSION.tmp"
    mv "${STAGE_DIR}/VERSION.tmp" "${INSTALL_DIR}/VERSION"
    SWAP_DONE=1

    rm -rf "${STAGE_DIR}"
    trap - EXIT

    FINAL_APP_REAL="$(cd "${INSTALL_DIR}" && pwd -P)/StenelHelper.app"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "${FINAL_APP_REAL}"
    echo "Installed: ${FINAL_APP_REAL} (VERSION=${VERSION})"
fi

if [[ "${DO_TARBALL}" -eq 1 ]]; then
    echo "==> Packaging release tarball into ${DIST_DIR}..."
    # Exclude upstream GitHub Actions prebuilt sherpa-onnx runner paths; block any personal home path.
    LEAKED_PATHS="$(strings "${BIN_PATH}" | grep -E '/[U]sers/|/[h]ome/' | grep -v -E '^/[U]sers/runner/work/' || true)"
    if [[ -n "${LEAKED_PATHS}" ]]; then
        echo "error: personal home path leaked into binary string table:" >&2
        printf '%s\n' "${LEAKED_PATHS}" | head -n 10 >&2
        exit 1
    fi

    mkdir -p "${DIST_DIR}"
    TARBALL_NAME="stenel-helper-v${VERSION}-arm64-macos.tar.gz"
    TARBALL_PATH="${DIST_DIR}/${TARBALL_NAME}"
    SHA_PATH="${TARBALL_PATH}.sha256"

    COPYFILE_DISABLE=1 tar -czf "${TARBALL_PATH}" -C "${BUILD_DIR}" StenelHelper.app
    (
        cd "${DIST_DIR}"
        shasum -a 256 "${TARBALL_NAME}" > "${TARBALL_NAME}.sha256"
    )
    echo "Packaged: ${TARBALL_PATH}"
    cat "${SHA_PATH}"
fi
