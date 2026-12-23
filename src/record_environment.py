"""Download and record the exact package environment used for a benchmark run."""
from __future__ import annotations
import json
import platform
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

from src.common import PROJECT_ROOT, load_config, resolve_project_path


def main() -> None:
    config = load_config()
    try:
        packages = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines()
    except Exception as exc:
        packages = [f"pip freeze failed: {exc}"]
    record = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "package_versions": packages,
        "config_path": config["_config_path"],
    }
    path = resolve_project_path("results/environment.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
