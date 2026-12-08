#!/usr/bin/env bash
set -euo pipefail

# Reproducibly fetch and verify sherpa-onnx v2.0.3 macOS arm64 static C API
# libraries and matching c-api.h header into <repo>/vendor/sherpa-onnx/.
#
# Usage:
#   fetch-sherpa-onnx.sh [--force]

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
MANIFEST="${REPO_ROOT}/assets.sha256"
VENDOR_DIR="${REPO_ROOT}/vendor/sherpa-onnx"

FORCE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --force)
            FORCE=1
            shift
            ;;
        -h|--help)
            cat <<EOF
Usage: $(basename "$0") [--force]

Fetch and SHA-256 verify sherpa-onnx v2.0.3 arm64 static libraries and c-api.h
into vendor/sherpa-onnx/ using hashes locked in assets.sha256.
EOF
            exit 0
            ;;
        *)
            echo "error: unknown option '$1'" >&2
            exit 2
            ;;
    esac
done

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

manifest_lookup() {
    local asset_id="$1"
    local field="$2"
    awk -v id="${asset_id}" -v col="${field}" '
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        $2 == id { print $col; found = 1; exit }
        END { if (!found) exit 1 }
    ' "${MANIFEST}"
}

if [[ ! -f "${MANIFEST}" ]]; then
    echo "error: missing asset manifest at ${MANIFEST}" >&2
    exit 1
fi

ARCHIVE_SHA256="$(manifest_lookup sherpa_archive 1)"
ARCHIVE_URL="$(manifest_lookup sherpa_archive 4)"
HEADER_SHA256="$(manifest_lookup sherpa_header 1)"
HEADER_URL="$(manifest_lookup sherpa_header 4)"
ARCHIVE_NAME="$(basename "${ARCHIVE_URL}")"

has_verified_vendor() {
    local lib
    for lib in "${SHERPA_STATIC_LIBS[@]}"; do
        [[ -f "${VENDOR_DIR}/lib/lib${lib}.a" ]] || return 1
    done
    local hdr="${VENDOR_DIR}/include/sherpa-onnx/c-api/c-api.h"
    [[ -f "${hdr}" ]] || return 1
    (
        cd "$(dirname "${hdr}")"
        echo "${HEADER_SHA256}  $(basename "${hdr}")" | shasum -a 256 -c - >/dev/null 2>&1
    )
}

if [[ "${FORCE}" -eq 0 ]] && has_verified_vendor; then
    echo "Verified sherpa-onnx vendor already up to date: ${VENDOR_DIR}"
    exit 0
fi

TMP_DIR="$(mktemp -d "${REPO_ROOT}/.tmp-sherpa-XXXXXX.noindex")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "==> Downloading ${ARCHIVE_NAME}..."
curl -fsSL --retry 3 --retry-delay 2 "${ARCHIVE_URL}" -o "${TMP_DIR}/${ARCHIVE_NAME}"
(
    cd "${TMP_DIR}"
    echo "${ARCHIVE_SHA256}  ${ARCHIVE_NAME}" | shasum -a 256 -c -
)

echo "==> Downloading sherpa-onnx c-api.h..."
curl -fsSL --retry 3 --retry-delay 2 "${HEADER_URL}" -o "${TMP_DIR}/c-api.h"
(
    cd "${TMP_DIR}"
    echo "${HEADER_SHA256}  c-api.h" | shasum -a 256 -c -
)

echo "==> Extracting into ${VENDOR_DIR}..."
STAGE_VENDOR="${TMP_DIR}/sherpa-onnx"
mkdir -p "${STAGE_VENDOR}/lib" "${STAGE_VENDOR}/include/sherpa-onnx/c-api"
tar -xjf "${TMP_DIR}/${ARCHIVE_NAME}" -C "${STAGE_VENDOR}" --strip-components=1
cp "${TMP_DIR}/c-api.h" "${STAGE_VENDOR}/include/sherpa-onnx/c-api/c-api.h"

for lib in "${SHERPA_STATIC_LIBS[@]}"; do
    if [[ ! -f "${STAGE_VENDOR}/lib/lib${lib}.a" ]]; then
        echo "error: archive did not contain expected static library lib${lib}.a" >&2
        exit 1
    fi
done

mkdir -p "$(dirname "${VENDOR_DIR}")"
rm -rf "${VENDOR_DIR}"
mv "${STAGE_VENDOR}" "${VENDOR_DIR}"

echo "Ready: ${VENDOR_DIR}"
ls -lh "${VENDOR_DIR}/lib/libsherpa-onnx-c-api.a" \
    "${VENDOR_DIR}/lib/libonnxruntime.a" \
    "${VENDOR_DIR}/include/sherpa-onnx/c-api/c-api.h"
