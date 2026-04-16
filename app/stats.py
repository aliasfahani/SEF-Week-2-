import json
from pathlib import Path
from typing import Dict


def load_training_stats(artifacts_dir: Path) -> Dict[str, float]:
    with open(artifacts_dir / "training_stats.json", "r", encoding="utf-8") as f:
        return json.load(f)
