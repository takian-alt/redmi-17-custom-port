#!/usr/bin/env bash
set -euo pipefail

# Triggers a GitHub Actions APK build and GitHub Release by creating & pushing a v* tag.
# Usage:
#   ./scripts/release.sh           # releases current versionName from app/build.gradle.kts
#   ./scripts/release.sh 0.7.0     # bumps versionName to 0.7.0, increments versionCode, commits, tags & pushes
#   ./scripts/release.sh v0.7.0    # same as above

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GRADLE_FILE="${ROOT_DIR}/app/build.gradle.kts"

cd "${ROOT_DIR}"

if ! command -v git >/dev/null 2>&1; then
    echo "Error: git is required." >&2
    exit 1
fi

CURRENT_NAME="$(sed -nE 's/^[[:space:]]*versionName[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "${GRADLE_FILE}" | head -n1)"
CURRENT_CODE="$(sed -nE 's/^[[:space:]]*versionCode[[:space:]]*=[[:space:]]*([0-9]+).*/\1/p' "${GRADLE_FILE}" | head -n1)"

if [[ -z "${CURRENT_NAME}" || -z "${CURRENT_CODE}" ]]; then
    echo "Error: could not read versionName/versionCode from ${GRADLE_FILE}" >&2
    exit 1
fi

RAW_INPUT="${1:-${CURRENT_NAME}}"
NEW_NAME="${RAW_INPUT#v}"
TAG="v${NEW_NAME}"

if [[ ! "${NEW_NAME}" =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
    echo "Error: invalid version '${RAW_INPUT}'. Expected e.g. 0.7.0 or v0.7.0" >&2
    exit 1
fi

if git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
    echo "Error: tag '${TAG}' already exists locally. Pick a new version or delete the tag first." >&2
    exit 1
fi

if [[ -n "$(git status --porcelain)" ]]; then
    echo "Error: working tree has uncommitted changes. Commit or stash them before releasing." >&2
    git status --short >&2
    exit 1
fi

if [[ "${NEW_NAME}" != "${CURRENT_NAME}" ]]; then
    NEW_CODE=$((CURRENT_CODE + 1))
    echo "Bumping version: ${CURRENT_NAME} (${CURRENT_CODE}) -> ${NEW_NAME} (${NEW_CODE})"
    sed -i -E "s/^([[:space:]]*versionCode[[:space:]]*=[[:space:]]*)[0-9]+/\1${NEW_CODE}/" "${GRADLE_FILE}"
    sed -i -E "s/^([[:space:]]*versionName[[:space:]]*=[[:space:]]*)\"[^\"]+\"/\1\"${NEW_NAME}\"/" "${GRADLE_FILE}"
    git add "${GRADLE_FILE}"
    git commit -m "chore(release): bump version to ${TAG}"
fi

echo "Creating tag ${TAG}..."
git tag -a "${TAG}" -m "Release ${TAG}"

echo "Pushing main and ${TAG} to origin..."
git push origin HEAD:main
git push origin "${TAG}"

REMOTE_URL="$(git remote get-url origin | sed -E 's/\.git$//')"
echo ""
echo "Release ${TAG} triggered!"
echo "Actions:  ${REMOTE_URL}/actions"
echo "Releases: ${REMOTE_URL}/releases/tag/${TAG}"
