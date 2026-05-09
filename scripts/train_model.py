"""Train both models (LinReg baseline + XGBoost + SHAP).

Example:
    python -m scripts.train_model
    python -m scripts.train_model --test-size 0.25
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.modeling.train import train


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--random-state", type=int, default=42)
    args = p.parse_args()

    summary = train(test_size=args.test_size, random_state=args.random_state)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
