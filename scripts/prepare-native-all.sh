#!/usr/bin/env bash
set -euo pipefail

# Download native artifacts produced by native-artifacts.yml and stage them for native-all.
# Required: GH_TOKEN or GITHUB_TOKEN with Actions artifact read access.
# Optional: RECKONING_REPOSITORY, RECKONING_SHA, RECKONING_NATIVE_RUN_ID, NATIVE_ALL_STAGE

GH_TOKEN="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
if [[ -z "${GH_TOKEN}" ]]; then
  printf '%s\n' "GH_TOKEN or GITHUB_TOKEN is required" >&2
  exit 2
fi

repository="${RECKONING_REPOSITORY:-edwardcapriolo/reckoning}"
sha="${RECKONING_SHA:-$(git rev-parse HEAD)}"
workflow="native-artifacts.yml"
stage="${NATIVE_ALL_STAGE:-native-all/target/native-all-staged}"
api="https://api.github.com/repos/${repository}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

auth_header="Authorization: Bearer ${GH_TOKEN}"
accept_header="Accept: application/vnd.github+json"

api_get() {
  curl --fail --silent --show-error --location \
    --retry 4 --retry-delay 5 --retry-all-errors \
    -H "$auth_header" -H "$accept_header" "$1"
}

if [[ -n "${RECKONING_NATIVE_RUN_ID:-}" ]]; then
  run_id="$RECKONING_NATIVE_RUN_ID"
else
  runs_json="$(api_get "${api}/actions/workflows/${workflow}/runs?head_sha=${sha}&status=success&per_page=20")"
  run_id="$(printf '%s' "$runs_json" | python3 -c '
import json, sys
runs = json.load(sys.stdin).get("workflow_runs", [])
print(runs[0]["id"] if runs else "")
')"
  if [[ -z "$run_id" ]]; then
    printf 'No successful %s run found for %s\n' "$workflow" "$sha" >&2
    exit 1
  fi
fi

printf 'Using native artifact run %s for %s\n' "$run_id" "$sha"

artifacts_json="$(api_get "${api}/actions/runs/${run_id}/artifacts?per_page=100")"
printf '%s' "$artifacts_json" > "$tmp/artifacts.json"

python3 - "$tmp/artifacts.json" "$tmp/download" "$stage" "$api" "$auth_header" "$accept_header" <<'PY'
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

artifacts_file, download_dir, stage, api, auth_header, accept_header = sys.argv[1:]
download_dir = Path(download_dir)
stage = Path(stage)
download_dir.mkdir(parents=True, exist_ok=True)
classes = stage / "classes"
if stage.exists():
    shutil.rmtree(stage)
classes.mkdir(parents=True)

artifact_map = {
    "reckoning-native-linux-glibc-x86_64": "linux-x86_64",
    "reckoning-native-linux-glibc-aarch64": "linux-aarch_64",
    "reckoning-native-linux-musl-x86_64": "linux-musl-x86_64",
    "reckoning-native-macos-aarch64": "osx-aarch_64",
    "reckoning-native-macos-x86_64": "osx-x86_64",
}

artifacts = {item["name"]: item for item in json.load(open(artifacts_file))["artifacts"]}
missing = sorted(set(artifact_map) - set(artifacts))
if missing:
    raise SystemExit("Missing native artifacts: " + ", ".join(missing))

jar_copied = False
for artifact_name, classifier in artifact_map.items():
    item = artifacts[artifact_name]
    archive = download_dir / (artifact_name + ".zip")
    with archive.open("wb") as output:
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--retry", "4", "--retry-delay", "5", "--retry-all-errors",
            "-H", auth_header, "-H", accept_header, item["archive_download_url"]
        ], stdout=output, check=True)

    with zipfile.ZipFile(archive) as source:
        jars = [name for name in source.namelist() if name.endswith(".jar")]
        if len(jars) != 1:
            raise SystemExit(f"Expected one native jar in {artifact_name}, found {jars}")
        jar = jars[0]
        with zipfile.ZipFile(source.open(jar)) as native_jar:
            if not jar_copied:
                for name in native_jar.namelist():
                    if name.startswith("META-INF/native/") or name.endswith("/"):
                        continue
                    target = classes / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with native_jar.open(name) as input_file, target.open("wb") as output:
                        shutil.copyfileobj(input_file, output)
                jar_copied = True

            for name in native_jar.namelist():
                if not name.startswith("META-INF/native/lib/") or name.endswith("/"):
                    continue
                target = classes / "META-INF" / "native" / classifier / Path(name).name
                target.parent.mkdir(parents=True, exist_ok=True)
                with native_jar.open(name) as input_file, target.open("wb") as output:
                    shutil.copyfileobj(input_file, output)

print(f"Staged native-all classes and {len(artifact_map)} classifiers in {stage}")
PY
