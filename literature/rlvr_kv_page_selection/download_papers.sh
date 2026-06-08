#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST="${ROOT_DIR}/papers.tsv"
JOBS="${JOBS:-4}"

cd "${ROOT_DIR}"

is_pdf() {
  local file="$1"
  [[ -s "${file}" ]] && [[ "$(head -c 5 "${file}")" == "%PDF-" ]]
}

download_one() {
  local filename="$1"
  local pdf_url="$2"
  local tmp="${filename}.part"

  if is_pdf "${filename}"; then
    echo "exists ${filename}"
    return 0
  fi

  echo "download ${filename}"
  curl -fL --retry 3 --connect-timeout 20 --max-time 360 "${pdf_url}" -o "${tmp}"
  if is_pdf "${tmp}"; then
    mv "${tmp}" "${filename}"
    echo "saved ${filename}"
  else
    echo "not a valid pdf: ${filename}" >&2
    return 1
  fi
}

export -f is_pdf
export -f download_one

tail -n +2 "${MANIFEST}" \
  | awk -F '\t' '{print $1 " " $6}' \
  | xargs -P "${JOBS}" -n 2 bash -c 'download_one "$1" "$2"' _

echo "done"
