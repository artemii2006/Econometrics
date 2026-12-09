"""Download public source data required by the current ELP pipeline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREVALENCE_URL = (
    "https://static-content.springer.com/esm/"
    "art%3A10.3758%2Fs13428-018-1077-9/MediaObjects/"
    "13428_2018_1077_MOESM2_ESM.xlsx"
)
TRIALS_URL = "https://raw.githubusercontent.com/dmbates/EnglishLexicon.jl/main/ldt_raw.zip"


def fetch(url: str, target: Path, offline: bool) -> None:
    if target.exists():
        return
    if offline:
        raise FileNotFoundError(f"Offline mode: missing {target.relative_to(ROOT)}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    print(f"Downloading {target.relative_to(ROOT)}", flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Econometrics academic project"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            with temporary.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError(f"Corrupt archive: {target.name}")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def ensure_sources(*, trials: bool = False, offline: bool = False) -> dict:
    elp = ROOT / "work/elp/elp_official.csv"
    if not elp.exists():
        if offline:
            raise FileNotFoundError("Offline mode: missing work/elp/elp_official.csv")
        subprocess.run([sys.executable, str(ROOT / "work/elp/download.py")], cwd=ROOT, check=True)
    prevalence = ROOT / "work/elp_prevalence/ESM2.xlsx"
    fetch(PREVALENCE_URL, prevalence, offline)
    files = [elp, prevalence]
    if trials:
        trial_archive = ROOT / "work/elp_refinement/ldt_raw.zip"
        fetch(TRIALS_URL, trial_archive, offline)
        files.append(trial_archive)
    manifest = {
        "sources": {
            str(path.relative_to(ROOT)): {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            for path in files
        },
        "elp": "https://elexicon.wustl.edu/query13/query13.html",
        "prevalence": PREVALENCE_URL,
        "trials": TRIALS_URL if trials else None,
    }
    destination = ROOT / "outputs/elp_project/download_manifest.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    ensure_sources(trials=args.trials, offline=args.offline)


if __name__ == "__main__":
    main()
