"""Run QACS-IDS v9 from repository root. No downloads or repository operations."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.v9_integrity import OUT, digest, save

for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = "1"


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def test():
    # Archived releases import different modules with the same unqualified names.
    # Separate interpreters prevent their sys.path changes from affecting other tests.
    suites = {
        "current": ["tests"],
        "archived": [
            "results",
            "--import-mode=importlib",
            "--ignore=results/v3/within_domain/optimized_v2/vendor",
            "--ignore=results/v7/tests",
            "--ignore=results/v8/tests",
        ],
        "v7": ["results/v7/tests"],
        "v8": ["results/v8/tests"],
    }
    results = {}
    logs = []
    for name, paths in suites.items():
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--disable-warnings", *paths],
            cwd=ROOT,
            capture_output=True,
            text=True,
            errors="replace",
        )
        logs.append(name + "\n" + result.stdout + result.stderr)
        results[name] = dict(
            exit_code=result.returncode,
            command=result.args,
            summary=result.stdout.splitlines()[-1:],
            failed=[
                s
                for s in result.stdout.splitlines()
                if s.startswith(("FAILED ", "ERROR "))
            ],
        )
    (OUT / "pytest.log").write_text("\n".join(logs), encoding="utf8")
    code = max(item["exit_code"] for item in results.values())
    save("TEST_REPORT.json", dict(exit_code=code, suites=results, log="pytest.log"))
    if code:
        raise RuntimeError("Tests failed. See pytest.log")


def inventory():
    dirs = [
        "src",
        "scripts",
        "tests",
        "configs",
        "notebooks",
        "models",
        "results",
        "Data_sets",
    ]
    files = []
    for folder in dirs:
        for p in (ROOT / folder).rglob("*"):
            if not p.is_file() or OUT in p.parents or "__pycache__" in p.parts:
                continue
            s = p.stat()
            files.append(
                dict(
                    path=p.relative_to(ROOT).as_posix(),
                    bytes=s.st_size,
                    modified=s.st_mtime_ns,
                    sha256=digest(p)
                    if p.suffix in {".py", ".yaml", ".ipynb", ".md"}
                    else None,
                )
            )
    save("inventory.json", files)
    return files


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse verified capture and mapping artifacts",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Rebuild output from existing results",
    )
    args = parser.parse_args()
    from scripts import (
        v9_integrity,
        v9_mapping,
        v9_evidence,
        v9_recover,
        v9_development,
        v9_unsw,
        v9_regression,
    )

    failures = {}

    def phase(name, fn):
        start = time.time()
        try:
            fn()
        except Exception as exc:
            import traceback

            failures[name] = traceback.format_exc()
            print(name, exc, flush=True)
        with (OUT / "events.jsonl").open("a", encoding="utf8") as log:
            log.write(
                json.dumps(
                    dict(
                        phase=name,
                        start=start,
                        seconds=time.time() - start,
                        error=failures.get(name),
                    )
                )
                + "\n"
            )

    if not args.report_only:
        free = shutil.disk_usage(OUT).free
        save(
            "environment.json",
            dict(python=sys.version, system=platform.platform(), free_bytes=free),
        )
        files = inventory()
        inputs = sorted(
            [
                f
                for f in files
                if f["path"].startswith(("Data_sets/", "results/uniform_resolution/"))
                or f["path"]
                in (
                    "scripts/v9_integrity.py",
                    "scripts/v9_mapping.py",
                    "src/data/uniform_ground_truth.py",
                    "src/proposed/flows.py",
                )
            ],
            key=lambda f: f["path"],
        )
        state = OUT / "checkpoints.json"
        prior = read(state.name) if state.exists() and args.resume else {}

        def cached(name, fn, outputs):
            if (
                prior.get("inputs") == inputs
                and prior.get(name)
                and all(
                    (OUT / k).exists() and digest(OUT / k) == v
                    for k, v in prior[name].items()
                )
            ):
                return
            phase(name, fn)
            if name not in failures:
                if prior.get("inputs") != inputs:
                    prior.clear()
                prior["inputs"] = inputs
                prior[name] = {p.name: digest(p) for p in outputs()}
                save(state.name, prior)

        cached(
            "integrity",
            v9_integrity.integrity,
            lambda: [OUT / "DATASET_INTEGRITY_REPORT.json", OUT / "cic_captures.json"],
        )
        phase("historical", v9_evidence.history)
        phase("holm_sensitivity", v9_evidence.holm_audit)
        if "integrity" not in failures:
            archives = read("DATASET_INTEGRITY_REPORT.json")
            for name, role in [("UNSW-NB15.zip", "unsw"), ("TON-IOT.zip", "ton")]:
                members = archives[name].get("local", [])
                save(role + "_members.json", members)
                phase(
                    role + "_extract", lambda: v9_recover.recover(members, name, role)
                )
            if "unsw_extract" not in failures and (OUT / "unsw").exists():
                phase("unsw_alignment", v9_unsw.run)
                if "unsw_alignment" not in failures:
                    from scripts import v9_unsw_development

                    phase("unsw_temporal", v9_unsw_development.run)
                    if "unsw_temporal" not in failures:
                        from scripts import v9_unsw_regression

                        phase("unsw_regression", v9_unsw_regression.run)
            if (
                len(read("cic_captures.json")) == 5
                and all(m["verified"] for m in read("cic_captures.json"))
                and archives["GeneratedLabelledFlows.zip"].get("central_directory")
                and archives["GeneratedLabelledFlows.zip"]["first_bad_crc"] is None
            ):
                cached(
                    "cic",
                    v9_mapping.run,
                    lambda: [
                        OUT / "GROUND_TRUTH_MAPPING_AUDIT.json",
                        *OUT.glob("*workinghours*.parquet"),
                    ],
                )
                if "cic" not in failures:
                    from scripts import v9_source

                    phase("source_models", v9_source.run)
                    phase("development", v9_development.run)
                    if "development" not in failures:
                        phase("regression", v9_regression.run)
            else:
                failures["cic"] = "Invalid capture or label archive"
        from scripts import v9_replay

        phase("prediction_audit", v9_replay.run)
        phase("pytest", test)
        if (ROOT / ".git").exists():
            from scripts import v9_archive_check

            phase("historical_notebooks", v9_archive_check.run)
        save("failures.json", failures)
    from scripts import v9_report

    v9_report.build()
    if failures:
        raise SystemExit("Incomplete phases " + str(list(failures)))


if __name__ == "__main__":
    run()
