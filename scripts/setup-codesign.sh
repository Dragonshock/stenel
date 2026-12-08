#!/usr/bin/env bash
set -euo pipefail

# Idempotently create and import a local self-signed macOS code-signing certificate
# into the user's Login Keychain so EmacsSpeechHelper.app keeps a stable TCC Designated
# Requirement across rebuilds and upgrades.
#
# Usage:
#   setup-codesign.sh [--name "Emacs Speech Local Signer"]

CERT_NAME="Emacs Speech Local Signer"
KEYCHAIN_PATH="${HOME}/Library/Keychains/login.keychain-db"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--name <common-name>]

Idempotently ensures a local self-signed macOS code-signing certificate exists in
${KEYCHAIN_PATH}, authorized for /usr/bin/codesign without interactive prompts.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name)
            if [[ $# -lt 2 ]]; then
                echo "error: --name requires an argument" >&2
                exit 2
            fi
            CERT_NAME="$2"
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

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "error: setup-codesign.sh is only supported on macOS" >&2
    exit 1
fi

find_valid_identity_sha1() {
    security find-identity -v -p codesigning "${KEYCHAIN_PATH}" 2>/dev/null \
        | awk -v name="\"${CERT_NAME}\"" 'index($0, name) > 0 { print $2; exit }' || true
}

EXISTING_SHA1="$(find_valid_identity_sha1)"
if [[ "${EXISTING_SHA1}" =~ ^[0-9A-Fa-f]{40}$ ]]; then
    echo "Valid code-signing identity already exists:"
    echo "  Name:   ${CERT_NAME}"
    echo "  SHA-1:  ${EXISTING_SHA1}"
    echo "  Usage:  build-app.sh and install.sh will auto-detect this SHA-1 fingerprint."
    exit 0
fi

# Prevent duplicate certificate creation if the cert already exists in Keychain (e.g. untrusted).
if security find-certificate -c "${CERT_NAME}" -a "${KEYCHAIN_PATH}" >/dev/null 2>&1; then
    echo "Certificate '${CERT_NAME}' already exists in ${KEYCHAIN_PATH}, but is not yet trusted for code signing." >&2
    TMP_EXISTING="$(mktemp -d "${TMPDIR:-/tmp}/es-codesign-XXXXXX.noindex")"
    trap 'rm -rf "${TMP_EXISTING}"' EXIT
    if security find-certificate -c "${CERT_NAME}" -p "${KEYCHAIN_PATH}" > "${TMP_EXISTING}/existing.pem" 2>/dev/null; then
        echo "==> Attempting to mark existing certificate trusted for codeSign..."
        if security add-trusted-cert -r trustRoot -p codeSign -k "${KEYCHAIN_PATH}" "${TMP_EXISTING}/existing.pem"; then
            NEW_SHA1="$(find_valid_identity_sha1)"
            if [[ "${NEW_SHA1}" =~ ^[0-9A-Fa-f]{40}$ ]]; then
                echo "Trusted existing identity: ${NEW_SHA1}"
                exit 0
            fi
        fi
    fi
    cat >&2 <<EOF
Manual step required (never duplicates the certificate):
  1. Open Keychain Access -> login -> My Certificates -> "${CERT_NAME}"
  2. Expand "Trust" -> set "Code Signing" to "Always Trust"
  3. Re-run: security find-identity -v -p codesigning
EOF
    exit 1
fi

# Prefer macOS built-in LibreSSL (/usr/bin/openssl); detect OpenSSL 3.x and add -legacy for PKCS#12.
if [[ -x /usr/bin/openssl ]]; then
    OPENSSL_BIN="/usr/bin/openssl"
else
    OPENSSL_BIN="$(command -v openssl)"
fi

OPENSSL_VER="$("${OPENSSL_BIN}" version 2>/dev/null || true)"
P12_EXTRA_ARGS=()
if [[ "${OPENSSL_VER}" == OpenSSL\ 3.* ]]; then
    P12_EXTRA_ARGS+=(-legacy)
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/es-codesign-XXXXXX.noindex")"
trap 'rm -rf "${TMP_DIR}"' EXIT
chmod 700 "${TMP_DIR}"

CONF_FILE="${TMP_DIR}/codesign.cnf"
KEY_FILE="${TMP_DIR}/key.pem"
CERT_FILE="${TMP_DIR}/cert.pem"
P12_FILE="${TMP_DIR}/identity.p12"

# Generate an ephemeral random password for the temporary PKCS#12 import envelope.
P12_PASS="$("${OPENSSL_BIN}" rand -hex 24)"

cat > "${CONF_FILE}" <<EOF
[req]
distinguished_name = req_dn
x509_extensions = v3_codesign
prompt = no

[req_dn]
CN = ${CERT_NAME}

[v3_codesign]
basicConstraints = critical, CA:false
keyUsage = critical, digitalSignature
extendedKeyUsage = critical, codeSigning
subjectKeyIdentifier = hash
EOF

echo "==> Generating 10-year self-signed code-signing certificate (${CERT_NAME})..."
"${OPENSSL_BIN}" req -x509 -newkey rsa:2048 -sha256 -days 3650 -nodes \
    -keyout "${KEY_FILE}" \
    -out "${CERT_FILE}" \
    -config "${CONF_FILE}" >/dev/null 2>&1

"${OPENSSL_BIN}" pkcs12 -export \
    "${P12_EXTRA_ARGS[@]}" \
    -inkey "${KEY_FILE}" \
    -in "${CERT_FILE}" \
    -passout "pass:${P12_PASS}" \
    -out "${P12_FILE}" >/dev/null 2>&1

echo "==> Importing identity into ${KEYCHAIN_PATH} (allowing /usr/bin/codesign access)..."
security import "${P12_FILE}" \
    -k "${KEYCHAIN_PATH}" \
    -P "${P12_PASS}" \
    -f pkcs12 \
    -T /usr/bin/codesign \
    -T /usr/bin/security >/dev/null

echo "==> Setting code-signing trust on ${CERT_NAME} (macOS may prompt for your login password)..."
if ! security add-trusted-cert -r trustRoot -p codeSign -k "${KEYCHAIN_PATH}" "${CERT_FILE}"; then
    cat >&2 <<EOF
warning: automatic trust update was declined or requires interactive authorization.
To trust "${CERT_NAME}" manually:
  1. Open Keychain Access -> login -> My Certificates -> "${CERT_NAME}"
  2. Expand "Trust" -> set "Code Signing" to "Always Trust"
EOF
fi

FINAL_SHA1="$(find_valid_identity_sha1)"
if [[ "${FINAL_SHA1}" =~ ^[0-9A-Fa-f]{40}$ ]]; then
    echo "Ready! Code-signing identity verified:"
    echo "  Name:   ${CERT_NAME}"
    echo "  SHA-1:  ${FINAL_SHA1}"
    echo "  Note:   scripts/build-app.sh and scripts/install.sh auto-detect this certificate."
    echo "          You may also export EMACS_SPEECH_CODESIGN_ID=\"${FINAL_SHA1}\"."
else
    echo "Certificate imported, pending trust activation. Verify with:"
    echo "  security find-identity -v -p codesigning"
fi
