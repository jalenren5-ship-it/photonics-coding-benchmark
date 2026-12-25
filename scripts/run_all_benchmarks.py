"""Run all reference solutions and pytest verification suites across all benchmark tasks."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], env: dict[str, str] | None = None) -> None:
    print(f"\n>>> {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, cwd=REPO_ROOT)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main() -> None:
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="photonics_bench_") as tmp:
        tmp_path = Path(tmp)

        # Task 01
        t1 = REPO_ROOT / "tasks" / "task_01_peano_smatrix_opt"
        out1 = tmp_path / "task01" / "screening_result.json"
        _run([py, str(t1 / "solution" / "solve.py"), "--config", str(t1 / "data" / "network_config.json"), "--output", str(out1)])
        env1 = os.environ.copy()
        env1["TASK01_CONFIG"] = str(t1 / "data" / "network_config.json")
        env1["TASK01_OUTPUT"] = str(out1)
        _run([py, "-m", "pytest", "-v", str(t1 / "tests" / "test_outputs.py")], env=env1)

        # Task 02
        t2 = REPO_ROOT / "tasks" / "task_02_spectral_reconstruction"
        out2 = tmp_path / "task02"
        _run([py, str(t2 / "solution" / "solve.py"), "--data-dir", str(t2 / "data"), "--output-dir", str(out2)])
        env2 = os.environ.copy()
        env2["TASK02_DATA_DIR"] = str(t2 / "data")
        env2["TASK02_OUTPUT_DIR"] = str(out2)
        _run([py, "-m", "pytest", "-v", str(t2 / "tests" / "test_outputs.py")], env=env2)

        # Task 03
        t3 = REPO_ROOT / "tasks" / "task_03_coupler_sweep_qa"
        out3 = tmp_path / "task03"
        _run([py, str(t3 / "solution" / "solve.py"), "--data-dir", str(t3 / "data"), "--output-dir", str(out3)])
        env3 = os.environ.copy()
        env3["TASK03_DATA_DIR"] = str(t3 / "data")
        env3["TASK03_OUTPUT_DIR"] = str(out3)
        _run([py, "-m", "pytest", "-v", str(t3 / "tests" / "test_outputs.py")], env=env3)

    print("\nALL 3 PHOTONICS CODING BENCHMARK TASKS PASSED VERIFICATION!")


if __name__ == "__main__":
    main()
