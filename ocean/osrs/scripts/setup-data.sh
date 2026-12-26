#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OSRS_ROOT="${ROOT}/ocean/osrs"
MANIFEST="${OSRS_ASSET_MANIFEST:-${OSRS_ROOT}/asset_manifest.json}"
DATA_DIR="${OSRS_DATA_DIR:-${OSRS_ROOT}/data}"
DOWNLOAD_DIR="${OSRS_ASSET_DOWNLOAD_DIR:-${DATA_DIR}/.download}"
MANIFEST_TOOL="${OSRS_ROOT}/scripts/osrs_asset_manifest.py"

need() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "setup-osrs-data: missing required command: $1" >&2
        exit 1
    fi
}

verify_sha256() {
    local expected="$1"
    local path="$2"
    if command -v sha256sum >/dev/null 2>&1; then
        echo "${expected}  ${path}" | sha256sum -c -
        return
    fi
    if command -v shasum >/dev/null 2>&1; then
        echo "${expected}  ${path}" | shasum -a 256 -c -
        return
    fi
    echo "setup-osrs-data: missing required command: sha256sum or shasum" >&2
    exit 1
}

download() {
    local url="$1"
    local out="$2"
    echo "setup-osrs-data: downloading ${url}"
    curl -fL --retry 3 --retry-delay 2 -o "${out}" "${url}"
}

need python3
archive=$(python3 "${MANIFEST_TOOL}" archive-tsv "${MANIFEST}")
IFS=$'\t' read -r archive_name archive_url archive_sha strip_components <<< "$archive"

if [ "${OSRS_ASSET_SETUP_FORCE:-0}" != "1" ]; then
    if missing=$(python3 "${MANIFEST_TOOL}" missing-required "${MANIFEST}" "${DATA_DIR}"); then
        echo "setup-osrs-data: loose assets satisfy ${archive_name}"
        exit 0
    else
        rc=$?
        [[ $rc == 1 && -n $missing ]] || exit "$rc"
    fi
fi

need tar
mkdir -p "${DATA_DIR}"
archive_path="${DOWNLOAD_DIR}/${archive_name}"
if [ ! -f "${archive_path}" ] || ! verify_sha256 "${archive_sha}" "${archive_path}" >/dev/null 2>&1; then
    need curl
    mkdir -p "${DOWNLOAD_DIR}"
    tmp_archive=$(mktemp "${DOWNLOAD_DIR}/.${archive_name}.XXXXXX")
    trap 'rm -f -- "$tmp_archive"' EXIT
    download "${archive_url}" "${tmp_archive}"
    verify_sha256 "${archive_sha}" "${tmp_archive}"
    mv "${tmp_archive}" "${archive_path}"
    trap - EXIT
fi

echo "setup-osrs-data: extracting ${archive_name} into ${DATA_DIR}"
tar_args=(-xzf "${archive_path}" --exclude='._*' --exclude='*/._*')
if [ "$(uname -s)" = "Linux" ]; then
    tar_args+=(--warning=no-unknown-keyword)
fi
# Only publish complete files. Interrupted extraction must not satisfy the loose-file check.
stage=$(mktemp -d "${DATA_DIR}/.${archive_name}.XXXXXX")
trap 'rm -rf -- "${stage}"' EXIT
tar "${tar_args[@]}" --strip-components="${strip_components}" -C "${stage}"

if ! python3 "${MANIFEST_TOOL}" missing-required "${MANIFEST}" "${stage}" >&2; then
    echo "setup-osrs-data: install did not satisfy manifest" >&2
    exit 1
fi

python3 - "${stage}" "${DATA_DIR}" <<'PY'
from pathlib import Path
import sys


def install(src, dst):
    for path in src.iterdir():
        target = dst / path.name
        if path.is_dir():
            target.mkdir(exist_ok=True)
            install(path, target)
        else:
            path.replace(target)


install(Path(sys.argv[1]), Path(sys.argv[2]))
PY

echo "setup-osrs-data: ready"
