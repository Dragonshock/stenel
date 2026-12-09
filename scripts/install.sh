#!/usr/bin/env bash
set -euo pipefail

# Install StenelHelper.app (from GitHub Releases or local source fallback) and
# download/verify all required ONNX models with zero duplicate download when matching
# copies already exist on disk.
#
# Usage:
#   install.sh [options]
#
# Options:
#   --version <ver>       Helper version (default: from VERSION / Cargo.toml / 0.3.0)
#   --repo <owner/repo>   GitHub repository (default: Dragonshock/stenel)
#   --install-dir <dir>   Helper install dir (default: ~/.config/emacs/var/stenel.noindex)
#   --models-dir <dir>    Models root dir (default: ${XDG_DATA_HOME:-~/.local/share}/stenel/models)
#   --sign-id <id>        Code-signing identity / 40-hex SHA-1 (overrides STENEL_CODESIGN_ID)
#   --archive <tar.gz>    Install Helper offline from local tarball (never accesses network for Helper)
#   --sha256 <hex>        Expected SHA-256 hex digest for Helper tarball
#   --checksums <file>    Local checksum file for Helper tarball
#   --cache-dir <dir>     Extra local directory to scan for hash-matching model reuse
#   --source <mode>       Paraformer download source: auto (default), hf, or github
#   --models-only         Skip Helper installation; only ensure & verify models
#   --skip-models         Install Helper only; skip model verification/download
#   --source-fallback     Fall back to local source build (build-app.sh) if Release download fails
#   --verify-only         Verify existing models without downloading anything
#   --mlx                 Install/update the local MLX Qwen3-ASR runtime + weights (macOS arm64)
#   --mlx-model <repo>    MLX model repo or local snapshot path for --mlx
#   --mlx-verify-only     Verify the MLX venv + cached weights only (no download, no install)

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

REPO="${STENEL_REPO:-Dragonshock/stenel}"
INSTALL_DIR="${STENEL_INSTALL_DIR:-${HOME}/.config/emacs/var/stenel.noindex}"
MODELS_DIR="${STENEL_MODELS_DIR:-${XDG_DATA_HOME:-${HOME}/.local/share}/stenel/models}"
VERSION_ARG=""
SIGN_ID_ARG=""
LOCAL_ARCHIVE=""
EXPECTED_SHA_ARG=""
CHECKSUMS_ARG=""
EXTRA_CACHE_DIR="${STENEL_MODEL_CACHE_DIR:-}"
SOURCE_MODE="auto"
MODELS_ONLY=0
SKIP_MODELS=0
SOURCE_FALLBACK=0
VERIFY_ONLY=0
MLX_MODE=0
MLX_VERIFY_ONLY=0
MLX_MODEL="${STENEL_MLX_MODEL:-mlx-community/Qwen3-ASR-1.7B-8bit}"
MLX_PACKAGE="mlx-qwen3-asr==0.4.4"
STENEL_LOCAL_DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/stenel"
MLX_VENV_DIR="${STENEL_MLX_VENV_DIR:-${STENEL_LOCAL_DATA_DIR}/mlx-venv}"
MLX_VENV_PYTHON="${MLX_VENV_DIR}/bin/python"
MLX_SCRIPT_SRC="${REPO_ROOT}/scripts/stenel-mlx-asr.py"
MLX_SCRIPT_TARGET="${STENEL_LOCAL_DATA_DIR}/stenel-mlx-asr.py"

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --version <ver>       Helper version (default: from VERSION / Cargo.toml / 0.3.0)
  --repo <owner/repo>   GitHub repository (default: ${REPO})
  --install-dir <dir>   Helper install dir (default: ~/.config/emacs/var/stenel.noindex)
  --models-dir <dir>    Models root dir (default: \${XDG_DATA_HOME:-~/.local/share}/stenel/models)
  --sign-id <id>        Code-signing identity / 40-hex SHA-1
  --archive <tar.gz>    Install Helper offline from local tarball
  --sha256 <hex>        Expected SHA-256 hex digest for Helper tarball
  --checksums <file>    Local checksum file for Helper tarball
  --cache-dir <dir>     Extra local directory to scan for hash-matching model reuse
  --source <mode>       Paraformer download source: auto (default), hf, or github
  --models-only         Skip Helper install; only install/verify models
  --skip-models         Install Helper only; skip models
  --source-fallback     Build Helper locally via build-app.sh if Release download fails
  --verify-only         Verify models only without downloading
  --mlx                 Install/update the local MLX Qwen3-ASR runtime + weights (macOS arm64)
  --mlx-model <repo>    MLX model repo or local snapshot path for --mlx
                        (default: mlx-community/Qwen3-ASR-1.7B-8bit)
  --mlx-verify-only     Verify the MLX venv + cached weights only (no download, no install)
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            VERSION_ARG="$2"; shift 2 ;;
        --repo)
            REPO="$2"; shift 2 ;;
        --install-dir)
            INSTALL_DIR="$2"; shift 2 ;;
        --models-dir)
            MODELS_DIR="$2"; shift 2 ;;
        --sign-id)
            SIGN_ID_ARG="$2"; shift 2 ;;
        --archive)
            LOCAL_ARCHIVE="$2"; shift 2 ;;
        --sha256)
            EXPECTED_SHA_ARG="$2"; shift 2 ;;
        --checksums)
            CHECKSUMS_ARG="$2"; shift 2 ;;
        --cache-dir)
            EXTRA_CACHE_DIR="$2"; shift 2 ;;
        --source)
            SOURCE_MODE="$2"; shift 2 ;;
        --models-only)
            MODELS_ONLY=1; shift ;;
        --skip-models)
            SKIP_MODELS=1; shift ;;
        --source-fallback)
            SOURCE_FALLBACK=1; shift ;;
        --verify-only)
            VERIFY_ONLY=1; shift ;;
        --mlx)
            MLX_MODE=1; shift ;;
        --mlx-model)
            if [[ $# -lt 2 ]]; then
                echo "error: --mlx-model requires a repo or path argument" >&2
                exit 2
            fi
            MLX_MODEL="$2"; MLX_MODE=1; shift 2 ;;
        --mlx-verify-only)
            MLX_VERIFY_ONLY=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "error: unknown option '$1'" >&2
            usage >&2
            exit 2 ;;
    esac
done

case "${SOURCE_MODE}" in
    auto|hf|github) ;;
    *)
        echo "error: unsupported --source '${SOURCE_MODE}' (expected auto, hf, or github)" >&2
        exit 2
        ;;
esac

if [[ "${MLX_MODE}" -eq 0 ]] && [[ "${MLX_VERIFY_ONLY}" -eq 0 ]] && [[ ! -f "${MANIFEST}" ]]; then
    echo "error: missing asset manifest at ${MANIFEST}" >&2
    exit 1
fi

resolve_version() {
    if [[ -n "${VERSION_ARG}" ]]; then
        printf '%s\n' "${VERSION_ARG}"
        return 0
    fi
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

manifest_lookup() {
    local asset_id="$1"
    local field="$2"
    awk -v id="${asset_id}" -v col="${field}" '
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        $2 == id { print $col; found = 1; exit }
        END { if (!found) exit 1 }
    ' "${MANIFEST}"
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

verify_file_sha256() {
    local path="$1"
    local expected="$2"
    [[ -f "${path}" ]] || return 1
    local dir base
    dir="$(dirname "${path}")"
    base="$(basename "${path}")"
    (
        cd "${dir}"
        echo "${expected}  ${base}" | shasum -a 256 -c - >/dev/null 2>&1
    )
}

extract_exact_checksum_line() {
    local checksum_file="$1"
    local archive_name="$2"
    local matches count
    matches="$(awk -v f="${archive_name}" '
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        {
            name = $2
            sub(/^\*/, "", name)
            if (name == f) { print $1 "  " f }
        }
    ' "${checksum_file}")"
    count="$(printf '%s\n' "${matches}" | awk 'NF > 0 { c++ } END { print c + 0 }')"
    if [[ "${count}" -ne 1 ]]; then
        return 1
    fi
    printf '%s\n' "${matches}"
}

download_release_asset() {
    local tag="$1"
    local filename="$2"
    local dest="$3"
    local url="https://github.com/${REPO}/releases/download/${tag}/${filename}"

    if curl -fsSL --retry 3 --retry-delay 2 "${url}" -o "${dest}" 2>/dev/null; then
        return 0
    fi

    if command -v gh >/dev/null 2>&1; then
        echo "  -> curl failed for ${filename}; retrying via gh release download (${REPO}@${tag})..."
        local dest_dir
        dest_dir="$(dirname "${dest}")"
        if gh release download "${tag}" --repo "${REPO}" --pattern "${filename}" --dir "${dest_dir}" --clobber >/dev/null 2>&1; then
            if [[ -f "${dest_dir}/${filename}" ]] && [[ "${dest_dir}/${filename}" != "${dest}" ]]; then
                mv "${dest_dir}/${filename}" "${dest}"
            fi
            [[ -f "${dest}" ]] && return 0
        fi
    fi

    return 1
}

install_helper_from_source_fallback() {
    echo "==> Falling back to local source build..."
    local sherpa_ok=0
    if [[ -n "${SHERPA_ONNX_VENDOR_DIR:-}" ]] && [[ -f "${SHERPA_ONNX_VENDOR_DIR}/lib/libonnxruntime.a" ]]; then
        sherpa_ok=1
    elif [[ -f "${REPO_ROOT}/vendor/sherpa-onnx/lib/libonnxruntime.a" ]]; then
        sherpa_ok=1
    elif [[ -f "${REPO_ROOT}/../v1/helper/vendor/sherpa-onnx/lib/libonnxruntime.a" ]]; then
        sherpa_ok=1
    fi
    if [[ "${sherpa_ok}" -eq 0 ]]; then
        "${SCRIPT_DIR}/fetch-sherpa-onnx.sh"
    fi
    local build_args=(--install --install-dir "${INSTALL_DIR}")
    if [[ -n "${SIGN_ID_ARG}" ]]; then
        build_args+=(--sign-id "${SIGN_ID_ARG}")
    fi
    "${SCRIPT_DIR}/build-app.sh" "${build_args[@]}"
}

install_helper() {
    if [[ "$(uname -s)" != "Darwin" ]] || [[ "$(uname -m)" != "arm64" ]]; then
        echo "error: StenelHelper requires macOS Apple Silicon (arm64)" >&2
        exit 1
    fi

    local version archive_name tag sign_id
    version="$(resolve_version)"
    archive_name="stenel-helper-v${version}-arm64-macos.tar.gz"
    tag="v${version}"
    sign_id="$(detect_codesign_identity)"

    mkdir -p "${INSTALL_DIR}"
    local stage_dir="${INSTALL_DIR}/.staging-$$.noindex"
    local final_app="${INSTALL_DIR}/StenelHelper.app"
    local old_moved=0
    local swap_done=0

    cleanup_helper_stage() {
        if [[ "${swap_done}" -eq 0 ]] && [[ "${old_moved}" -eq 1 ]] && [[ -d "${stage_dir}/old-app" ]]; then
            rm -rf "${final_app}" || true
            mv "${stage_dir}/old-app" "${final_app}" || true
        fi
        rm -rf "${stage_dir}"
    }
    trap cleanup_helper_stage EXIT

    rm -rf "${stage_dir}"
    mkdir -p "${stage_dir}"

    local archive_path="${stage_dir}/${archive_name}"
    local checksum_line=""

    if [[ -n "${LOCAL_ARCHIVE}" ]]; then
        # Strict offline mode: never invoke curl or gh.
        if [[ ! -f "${LOCAL_ARCHIVE}" ]]; then
            echo "error: local archive not found: ${LOCAL_ARCHIVE}" >&2
            exit 1
        fi
        archive_name="$(basename "${LOCAL_ARCHIVE}")"
        archive_path="${stage_dir}/${archive_name}"
        cp "${LOCAL_ARCHIVE}" "${archive_path}"

        if [[ -n "${EXPECTED_SHA_ARG}" ]]; then
            checksum_line="${EXPECTED_SHA_ARG}  ${archive_name}"
        elif [[ -n "${CHECKSUMS_ARG}" ]]; then
            checksum_line="$(extract_exact_checksum_line "${CHECKSUMS_ARG}" "${archive_name}")" || {
                echo "error: could not find unique SHA-256 entry for ${archive_name} in ${CHECKSUMS_ARG}" >&2
                exit 1
            }
        elif [[ -f "${LOCAL_ARCHIVE}.sha256" ]]; then
            checksum_line="$(extract_exact_checksum_line "${LOCAL_ARCHIVE}.sha256" "${archive_name}")" || {
                echo "error: invalid checksum file ${LOCAL_ARCHIVE}.sha256" >&2
                exit 1
            }
        elif [[ -f "$(dirname "${LOCAL_ARCHIVE}")/SHA256SUMS" ]]; then
            checksum_line="$(extract_exact_checksum_line "$(dirname "${LOCAL_ARCHIVE}")/SHA256SUMS" "${archive_name}")" || {
                echo "error: could not find unique entry for ${archive_name} in SHA256SUMS" >&2
                exit 1
            }
        else
            local manifest_sha
            manifest_sha="$(manifest_lookup "helper_release_v${version}" 1 2>/dev/null || true)"
            if [[ "${manifest_sha}" =~ ^[0-9A-Fa-f]{64}$ ]]; then
                checksum_line="${manifest_sha}  ${archive_name}"
            else
                echo "error: offline --archive install requires --sha256, --checksums, sibling .sha256/SHA256SUMS, or locked digest in assets.sha256" >&2
                exit 1
            fi
        fi
    else
        echo "==> Downloading ${archive_name} from GitHub Releases (${REPO}@${tag})..."
        if ! download_release_asset "${tag}" "${archive_name}" "${archive_path}"; then
            rm -rf "${stage_dir}"
            trap - EXIT
            if [[ "${SOURCE_FALLBACK}" -eq 1 ]]; then
                echo "warn: failed to download ${archive_name}; trying --source-fallback..." >&2
                install_helper_from_source_fallback
                return 0
            fi
            echo "error: failed to download ${archive_name} from ${REPO}@${tag} (use --source-fallback to build locally)" >&2
            exit 1
        fi

        if [[ -n "${EXPECTED_SHA_ARG}" ]]; then
            checksum_line="${EXPECTED_SHA_ARG}  ${archive_name}"
        elif [[ -n "${CHECKSUMS_ARG}" ]]; then
            checksum_line="$(extract_exact_checksum_line "${CHECKSUMS_ARG}" "${archive_name}")" || {
                echo "error: could not find unique SHA-256 entry for ${archive_name} in ${CHECKSUMS_ARG}" >&2
                exit 1
            }
        else
            local manifest_sha
            manifest_sha="$(manifest_lookup "helper_release_v${version}" 1 2>/dev/null || true)"
            if [[ "${manifest_sha}" =~ ^[0-9A-Fa-f]{64}$ ]]; then
                checksum_line="${manifest_sha}  ${archive_name}"
            else
                local remote_sha_file="${stage_dir}/${archive_name}.sha256"
                if download_release_asset "${tag}" "${archive_name}.sha256" "${remote_sha_file}"; then
                    checksum_line="$(extract_exact_checksum_line "${remote_sha_file}" "${archive_name}")" || {
                        echo "error: invalid remote ${archive_name}.sha256" >&2
                        exit 1
                    }
                elif download_release_asset "${tag}" "SHA256SUMS" "${stage_dir}/SHA256SUMS"; then
                    checksum_line="$(extract_exact_checksum_line "${stage_dir}/SHA256SUMS" "${archive_name}")" || {
                        echo "error: could not find unique entry for ${archive_name} in remote SHA256SUMS" >&2
                        exit 1
                    }
                else
                    echo "error: no SHA-256 checksum available for ${archive_name}; refusing unverified install" >&2
                    exit 1
                fi
            fi
        fi
    fi

    echo "==> Verifying Helper tarball SHA-256..."
    (
        cd "${stage_dir}"
        printf '%s\n' "${checksum_line}" | shasum -a 256 -c -
    )

    echo "==> Extracting inside .noindex staging directory..."
    local extract_dir="${stage_dir}/extracted"
    mkdir -p "${extract_dir}"
    tar -xzf "${archive_path}" -C "${extract_dir}"

    local staged_app="${extract_dir}/StenelHelper.app"
    if [[ ! -d "${staged_app}" ]]; then
        echo "error: archive did not contain StenelHelper.app" >&2
        exit 1
    fi

    echo "==> Clearing quarantine attribute & re-signing (identity: ${sign_id})..."
    xattr -dr com.apple.quarantine "${staged_app}" 2>/dev/null || true
    # Never pass --options runtime so local Keychain / ad-hoc TCC attribution stays intact.
    codesign --force --deep -s "${sign_id}" "${staged_app}"
    codesign --verify --deep --strict "${staged_app}"

    echo "==> Atomically swapping new inode into ${final_app}..."
    if [[ -e "${final_app}" ]]; then
        mv "${final_app}" "${stage_dir}/old-app"
        old_moved=1
    fi
    mv "${staged_app}" "${final_app}"
    printf '%s\n' "${version}" > "${stage_dir}/VERSION.tmp"
    mv "${stage_dir}/VERSION.tmp" "${INSTALL_DIR}/VERSION"
    swap_done=1

    rm -rf "${stage_dir}"
    trap - EXIT

    local final_app_real
    final_app_real="$(cd "${INSTALL_DIR}" && pwd -P)/StenelHelper.app"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "${final_app_real}"
    echo "Installed Helper: ${final_app_real} (VERSION=${version})"
}

# ============================================================================
# Local MLX Qwen3-ASR runtime (`--mlx` / `--mlx-model` / `--mlx-verify-only`)
# ============================================================================
#
# Everything lives under ${XDG_DATA_HOME:-~/.local/share}/stenel so the Helper keeps its
# single-binary footprint: an isolated uv-managed venv (no system Python pollution), a copy of
# scripts/stenel-mlx-asr.py, and the HuggingFace weight snapshot in the shared HF cache.

require_mlx_platform() {
    if [[ "$(uname -s)" != "Darwin" ]] || [[ "$(uname -m)" != "arm64" ]]; then
        echo "error: the local MLX Qwen3-ASR runtime requires macOS Apple Silicon (arm64)" >&2
        exit 1
    fi
}

install_mlx_sidecar_script() {
    if [[ ! -f "${MLX_SCRIPT_SRC}" ]]; then
        echo "error: missing MLX sidecar script at ${MLX_SCRIPT_SRC}" >&2
        return 1
    fi
    mkdir -p "${STENEL_LOCAL_DATA_DIR}"
    cp "${MLX_SCRIPT_SRC}" "${MLX_SCRIPT_TARGET}"
    chmod 0755 "${MLX_SCRIPT_TARGET}"
    echo "Installed MLX sidecar script: ${MLX_SCRIPT_TARGET}"
}

install_mlx_runtime() {
    require_mlx_platform
    mkdir -p "${STENEL_LOCAL_DATA_DIR}"

    if [[ -x "${MLX_VENV_PYTHON}" ]]; then
        echo "==> Reusing existing MLX venv: ${MLX_VENV_DIR}"
    elif command -v uv >/dev/null 2>&1; then
        echo "==> Creating isolated MLX venv with uv: ${MLX_VENV_DIR}"
        uv venv "${MLX_VENV_DIR}"
    else
        echo "warn: 'uv' not found; install it (https://docs.astral.sh/uv/) or rely on the python3 -m venv fallback below." >&2
        if ! command -v python3 >/dev/null 2>&1; then
            echo "error: neither 'uv' nor 'python3' is available; cannot create ${MLX_VENV_DIR}" >&2
            exit 1
        fi
        echo "==> Creating isolated MLX venv with python3 -m venv: ${MLX_VENV_DIR}"
        python3 -m venv "${MLX_VENV_DIR}"
    fi

    if [[ ! -x "${MLX_VENV_PYTHON}" ]]; then
        echo "error: venv interpreter missing at ${MLX_VENV_PYTHON}" >&2
        exit 1
    fi

    echo "==> Installing ${MLX_PACKAGE} into ${MLX_VENV_DIR}..."
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "${MLX_VENV_PYTHON}" "${MLX_PACKAGE}"
    else
        "${MLX_VENV_PYTHON}" -m pip install --upgrade pip
        "${MLX_VENV_PYTHON}" -m pip install "${MLX_PACKAGE}"
    fi

    install_mlx_sidecar_script

    echo "==> Pre-downloading MLX weights: ${MLX_MODEL}"
    STENEL_MLX_MODEL_REPO="${MLX_MODEL}" "${MLX_VENV_PYTHON}" - <<'PY'
import os
import sys

repo = os.environ["STENEL_MLX_MODEL_REPO"]
if os.path.isdir(repo):
    print("Using local MLX model directory: %s" % repo)
    raise SystemExit(0)
try:
    from huggingface_hub import snapshot_download

    path = snapshot_download(repo)
except Exception as exc:  # network down, bad repo id, disk full, ...
    print("error: failed to download %s: %s" % (repo, exc), file=sys.stderr)
    raise SystemExit(1)
print("Cached MLX model snapshot: %s" % path)
PY
}

verify_mlx_runtime() {
    local failed=0

    if [[ -x "${MLX_VENV_PYTHON}" ]]; then
        echo "MLX venv: ${MLX_VENV_DIR} (OK)"
    else
        echo "error: MLX venv interpreter not found at ${MLX_VENV_PYTHON} (run --mlx)" >&2
        failed=1
    fi

    if [[ -f "${MLX_SCRIPT_TARGET}" ]]; then
        echo "MLX sidecar script: ${MLX_SCRIPT_TARGET} (OK)"
    else
        echo "error: MLX sidecar script not found at ${MLX_SCRIPT_TARGET} (run --mlx)" >&2
        failed=1
    fi

    if [[ "${failed}" -eq 0 ]]; then
        echo "==> Verifying MLX imports and cached weights for ${MLX_MODEL} (offline)..."
        if ! STENEL_MLX_MODEL_REPO="${MLX_MODEL}" "${MLX_VENV_PYTHON}" - <<'PY'
import os
import sys

repo = os.environ["STENEL_MLX_MODEL_REPO"]
try:
    import mlx.core  # noqa: F401  (Metal backend smoke check)
    import mlx_qwen3_asr  # noqa: F401
    if os.path.isdir(repo):
        path = repo
    else:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo, local_files_only=True)
except Exception as exc:
    print("error: MLX runtime verify failed: %s" % exc, file=sys.stderr)
    raise SystemExit(1)
print("MLX runtime: OK (%s -> %s)" % (repo, path))
PY
        then
            failed=1
        fi
    fi

    if [[ "${failed}" -ne 0 ]]; then
        echo "MLX runtime verify: FAIL" >&2
        return 1
    fi
    echo "MLX runtime verify: PASS"
    return 0
}

# Link an already-verified local model file into target (prefer hard link, fall back to symlink).
reuse_verified_local_file() {
    local candidate="$1"
    local target="$2"
    local expected_sha="$3"

    [[ -f "${candidate}" ]] || return 1
    verify_file_sha256 "${candidate}" "${expected_sha}" || return 1

    mkdir -p "$(dirname "${target}")"
    rm -f "${target}"
    if ln "${candidate}" "${target}" 2>/dev/null; then
        echo "Reused (hard link, verified SHA-256): ${target} <- ${candidate}"
        return 0
    fi
    ln -s "${candidate}" "${target}"
    echo "Reused (symlink, verified SHA-256): ${target} <- ${candidate}"
    return 0
}

find_and_reuse_existing_model() {
    local rel_path="$1"
    local target="$2"
    local expected_sha="$3"

    local roots=(
        "${XDG_DATA_HOME:-${HOME}/.local/share}/emacs-speech/models"
        "${HOME}/Library/Application Support/EmacsVideoSubHelper/models"
        "${HOME}/Library/Application Support/EmacsMeetingHelper/models"
        "${REPO_ROOT}/assets"
        "${REPO_ROOT}/../v1/helper/assets"
        "${REPO_ROOT}/../v2/helper/assets"
    )
    if [[ -n "${EXTRA_CACHE_DIR}" ]]; then
        roots+=("${EXTRA_CACHE_DIR}")
    fi

    local root candidate
    for root in "${roots[@]}"; do
        candidate="${root}/${rel_path}"
        if reuse_verified_local_file "${candidate}" "${target}" "${expected_sha}"; then
            return 0
        fi
    done
    return 1
}

ensure_single_model() {
    local asset_id="$1"
    local expected_sha rel_path primary_url fallback_url target
    expected_sha="$(manifest_lookup "${asset_id}" 1)"
    rel_path="$(manifest_lookup "${asset_id}" 3)"
    primary_url="$(manifest_lookup "${asset_id}" 4)"
    fallback_url="$(manifest_lookup "${asset_id}" 5)"
    target="${MODELS_DIR}/${rel_path}"

    if verify_file_sha256 "${target}" "${expected_sha}"; then
        echo "Verified model (up-to-date): ${target}"
        return 0
    fi

    if [[ "${VERIFY_ONLY}" -eq 0 ]] && find_and_reuse_existing_model "${rel_path}" "${target}" "${expected_sha}"; then
        return 0
    fi

    if [[ "${VERIFY_ONLY}" -eq 1 ]]; then
        echo "error: model missing or SHA-256 mismatch: ${target}" >&2
        return 1
    fi

    mkdir -p "$(dirname "${target}")"
    local tmp_dir
    tmp_dir="$(mktemp -d "${MODELS_DIR}/.tmp-model-XXXXXX.noindex")"
    local tmp_file="${tmp_dir}/$(basename "${rel_path}")"

    echo "==> Downloading ${rel_path}..."
    local dl_ok=0
    if curl -fsSL --retry 3 --retry-delay 2 "${primary_url}" -o "${tmp_file}" 2>/dev/null; then
        dl_ok=1
    elif [[ "${asset_id}" == "silero_vad" ]] && command -v gh >/dev/null 2>&1; then
        if gh release download "assets-v1" --repo "${REPO}" --pattern "$(basename "${rel_path}")" --dir "${tmp_dir}" --clobber >/dev/null 2>&1; then
            dl_ok=1
        fi
    elif [[ "${fallback_url}" != "-" ]]; then
        if curl -fsSL --retry 3 --retry-delay 2 "${fallback_url}" -o "${tmp_file}" 2>/dev/null; then
            dl_ok=1
        fi
    fi

    if [[ "${dl_ok}" -eq 0 ]]; then
        rm -rf "${tmp_dir}"
        echo "error: failed to download ${rel_path}" >&2
        return 1
    fi

    if ! verify_file_sha256 "${tmp_file}" "${expected_sha}"; then
        rm -rf "${tmp_dir}"
        echo "error: SHA-256 verification failed for downloaded ${rel_path}" >&2
        return 1
    fi

    mv "${tmp_file}" "${target}"
    rm -rf "${tmp_dir}"
    echo "Ready model: ${target}"
}

ensure_paraformer_models() {
    local ids=(paraformer_encoder paraformer_decoder paraformer_tokens)
    local missing=()
    local id sha rel target

    for id in "${ids[@]}"; do
        sha="$(manifest_lookup "${id}" 1)"
        rel="$(manifest_lookup "${id}" 3)"
        target="${MODELS_DIR}/${rel}"
        if verify_file_sha256 "${target}" "${sha}"; then
            echo "Verified model (up-to-date): ${target}"
            continue
        fi
        if [[ "${VERIFY_ONLY}" -eq 0 ]] && find_and_reuse_existing_model "${rel}" "${target}" "${sha}"; then
            continue
        fi
        missing+=("${id}")
    done

    if [[ "${#missing[@]}" -eq 0 ]]; then
        return 0
    fi

    if [[ "${VERIFY_ONLY}" -eq 1 ]]; then
        echo "error: missing or invalid Paraformer INT8 files in ${MODELS_DIR}" >&2
        return 1
    fi

    local paraformer_name="sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en"
    local target_dir="${MODELS_DIR}/${paraformer_name}"
    mkdir -p "${target_dir}"
    local tmp_dir
    tmp_dir="$(mktemp -d "${MODELS_DIR}/.tmp-paraformer-XXXXXX.noindex")"
    local stage_dir="${tmp_dir}/${paraformer_name}"
    mkdir -p "${stage_dir}"

    download_paraformer_hf() {
        echo "==> Downloading missing Paraformer INT8 files from HuggingFace..."
        local mid murl mrel mbase
        for mid in "${missing[@]}"; do
            mrel="$(manifest_lookup "${mid}" 3)"
            murl="$(manifest_lookup "${mid}" 4)"
            mbase="$(basename "${mrel}")"
            echo "  -> ${mbase}"
            curl -fsSL --retry 3 --retry-delay 2 "${murl}" -o "${stage_dir}/${mbase}"
        done
    }

    download_paraformer_github() {
        local gh_url archive_file
        gh_url="$(manifest_lookup paraformer_encoder 5)"
        archive_file="${tmp_dir}/${paraformer_name}.tar.bz2"
        echo "==> Downloading Paraformer archive from GitHub (extracting INT8 files only)..."
        curl -fsSL --retry 3 --retry-delay 2 "${gh_url}" -o "${archive_file}"
        tar -xjf "${archive_file}" \
            -C "${stage_dir}" \
            --strip-components=1 \
            "${paraformer_name}/encoder.int8.onnx" \
            "${paraformer_name}/decoder.int8.onnx" \
            "${paraformer_name}/tokens.txt"
        rm -f "${archive_file}"
    }

    case "${SOURCE_MODE}" in
        hf)
            if ! download_paraformer_hf; then
                rm -rf "${tmp_dir}"
                return 1
            fi
            ;;
        github)
            if ! download_paraformer_github; then
                rm -rf "${tmp_dir}"
                return 1
            fi
            ;;
        auto)
            if ! download_paraformer_hf; then
                echo "warn: HuggingFace download failed; falling back to GitHub release archive..." >&2
                rm -rf "${stage_dir}"
                mkdir -p "${stage_dir}"
                if ! download_paraformer_github; then
                    rm -rf "${tmp_dir}"
                    return 1
                fi
            fi
            ;;
    esac

    for id in "${missing[@]}"; do
        sha="$(manifest_lookup "${id}" 1)"
        rel="$(manifest_lookup "${id}" 3)"
        local fname
        fname="$(basename "${rel}")"
        if ! verify_file_sha256 "${stage_dir}/${fname}" "${sha}"; then
            rm -rf "${tmp_dir}"
            echo "error: SHA-256 verification failed for ${rel}" >&2
            return 1
        fi
        mv "${stage_dir}/${fname}" "${MODELS_DIR}/${rel}"
        echo "Ready model: ${MODELS_DIR}/${rel}"
    done

    rm -rf "${tmp_dir}"
}

ensure_all_models() {
    MODELS_DIR="${MODELS_DIR%/}"
    mkdir -p "${MODELS_DIR}"
    ensure_single_model silero_vad
    ensure_single_model gtcrn
    ensure_single_model smart_turn
    ensure_paraformer_models
}

if [[ "${MLX_VERIFY_ONLY}" -eq 1 ]]; then
    verify_mlx_runtime
    exit 0
fi

if [[ "${MLX_MODE}" -eq 1 ]]; then
    install_mlx_runtime
    verify_mlx_runtime
    exit 0
fi

if [[ "${VERIFY_ONLY}" -eq 1 ]]; then
    ensure_all_models
    exit 0
fi

if [[ "${MODELS_ONLY}" -eq 0 ]]; then
    install_helper
fi

if [[ "${SKIP_MODELS}" -eq 0 ]]; then
    ensure_all_models
fi
