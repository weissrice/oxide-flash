#!/usr/bin/env bash
#
# Verify that the repository or a packaged release archive preserves all
# required first-party and third-party license/attribution notices.
#
# Usage:
#   ./scripts/verify-release-archive.sh --repo
#   ./scripts/verify-release-archive.sh path/to/oxide-flash-<ver>-<target>.tar.gz
#
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

REQUIRED_LICENSE_FILES=(
    "LICENSE"
    "THIRD_PARTY_NOTICES.md"
    "LICENSES/IK_LLAMA_CPP-MIT.txt"
    "LICENSES/LLAMAFILE-MIT.txt"
    "LICENSES/MIT.txt"
    "LICENSES/APACHE-2.0.txt"
    "LICENSES/UNLICENSE.txt"
)

die() {
    printf '[verify-licenses] ERROR: %s\n' "$*" >&2
    exit 1
}

log() {
    printf '[verify-licenses] %s\n' "$*"
}

check_notice_tree() {
    local root="$1"
    for rel in "${REQUIRED_LICENSE_FILES[@]}"; do
        local path="${root}/${rel}"
        [[ -f "${path}" ]] || die "Missing required file: ${rel}"
        [[ -s "${path}" ]] || die "Required file is empty: ${rel}"
    done

    grep -q "Copyright (c) 2026 Weiss Rice" "${root}/LICENSE" \
        || die "Root LICENSE missing Oxide Flash copyright notice"
    grep -q "The ggml authors" "${root}/LICENSES/IK_LLAMA_CPP-MIT.txt" \
        || die "IK_LLAMA_CPP-MIT.txt missing ggml copyright notice"
    grep -q "The llama.cpp authors" "${root}/LICENSES/IK_LLAMA_CPP-MIT.txt" \
        || die "IK_LLAMA_CPP-MIT.txt missing llama.cpp copyright notice"
    grep -q "The ik_llama.cpp authors" "${root}/LICENSES/IK_LLAMA_CPP-MIT.txt" \
        || die "IK_LLAMA_CPP-MIT.txt missing ik_llama.cpp copyright notice"
    grep -q "Mozilla Foundation" "${root}/LICENSES/LLAMAFILE-MIT.txt" \
        || die "LLAMAFILE-MIT.txt missing Mozilla Foundation copyright notice"
    grep -q "Apache License" "${root}/LICENSES/APACHE-2.0.txt" \
        || die "APACHE-2.0.txt missing Apache License text"
    grep -q "unlicense.org" "${root}/LICENSES/UNLICENSE.txt" \
        || die "UNLICENSE.txt missing Unlicense text"

    for marker in "ik_llama.cpp" "The ggml authors" "The llama.cpp authors" "Mozilla Foundation" "Jeffrey Quesnelle"; do
        grep -q "${marker}" "${root}/THIRD_PARTY_NOTICES.md" \
            || die "THIRD_PARTY_NOTICES.md missing required attribution marker: ${marker}"
    done
}

check_cargo_runtime_crates() {
    command -v cargo >/dev/null 2>&1 || die "cargo is required for --repo crate verification"
    command -v python3 >/dev/null 2>&1 || die "python3 is required for --repo crate verification"
    (
        cd "${REPO_ROOT}"
        python3 - <<'PY'
import json, subprocess, sys

meta = json.loads(subprocess.check_output(["cargo", "metadata", "--format-version=1"]).decode())
pkgs = {p["id"]: p for p in meta["packages"]}
resolve = {n["id"]: n for n in meta["resolve"]["nodes"]}
root_id = meta["resolve"]["root"]

runtime_ids = set()
def walk(pid):
    for dep in resolve[pid]["deps"]:
        dep_id = dep["pkg"]
        kinds = [dk["kind"] for dk in dep["dep_kinds"]]
        dep_pkg = pkgs[dep_id]
        is_pm = any("proc-macro" in t["kind"] for t in dep_pkg["targets"])
        if not all(k == "build" for k in kinds) and not is_pm:
            if dep_id not in runtime_ids:
                runtime_ids.add(dep_id)
                walk(dep_id)

walk(root_id)

with open("THIRD_PARTY_NOTICES.md", encoding="utf-8") as f:
    notices = f.read()

missing = []
for pid in sorted(runtime_ids, key=lambda i: pkgs[i]["name"]):
    name = pkgs[pid]["name"]
    if f"`{name}`" not in notices:
        missing.append(f"{name} {pkgs[pid]['version']} ({pkgs[pid].get('license')})")

if missing:
    print("[verify-licenses] ERROR: Runtime crates missing from THIRD_PARTY_NOTICES.md:", file=sys.stderr)
    for m in missing:
        print(f"  - {m}", file=sys.stderr)
    sys.exit(1)

print(f"[verify-licenses] Verified all {len(runtime_ids)} runtime Cargo crates are documented in THIRD_PARTY_NOTICES.md")
PY
    )
}

if [[ $# -ne 1 ]]; then
    die "Usage: $0 --repo | <release-archive.tar.gz>"
fi

if [[ "$1" == "--repo" ]]; then
    check_notice_tree "${REPO_ROOT}"
    check_cargo_runtime_crates
    log "Repository license and attribution check PASSED"
    exit 0
fi

ARCHIVE="$1"
[[ -f "${ARCHIVE}" ]] || die "Archive not found: ${ARCHIVE}"

TMPDIR="$(mktemp -d)"
trap 'rm -rf "${TMPDIR}"' EXIT

tar -xzf "${ARCHIVE}" -C "${TMPDIR}"

[[ -f "${TMPDIR}/oxide-flash" ]] || die "Archive missing oxide-flash binary"
check_notice_tree "${TMPDIR}"

# If compiled ik_llama.cpp shared libraries are bundled, verify they exist alongside notices
LIB_COUNT="$(find "${TMPDIR}/lib" -maxdepth 1 \( -name 'libllama*' -o -name 'libggml*' \) 2>/dev/null | wc -l | tr -d ' ')"
if [[ "${LIB_COUNT}" -eq 0 ]]; then
    die "Archive missing bundled libllama/libggml shared libraries in lib/"
fi

log "Archive $(basename "${ARCHIVE}") passed license compliance verification (${LIB_COUNT} native libs + ${#REQUIRED_LICENSE_FILES[@]} notice/license files)"
