from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_scale_end_to_end_smoke(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "benchmark_scale.py"),
            "--papers", "12",
            "--work-dir", str(tmp_path),
            "--stream-chunk-size", "5",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    result = json.loads(completed.stdout)
    validation = result["validation"]
    assert result["papers"] == 12
    assert result["throughput_papers_per_s"] > 0
    assert result["peak_memory_mb"] > 0
    assert validation["layer1_file"] is True
    assert validation["layer2_file"] is True
    assert validation["layer3_file"] is True
    assert validation["layer3_graph_status"] == "OK"
    assert validation["layer3_alerts"] > 0
    assert validation["resume_reused_all"] is True
    assert validation["resumed_summary_matches"] is True
