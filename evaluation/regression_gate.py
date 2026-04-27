import json
import sys
from pathlib import Path

THRESHOLDS = {
    "avg_faithfulness": 0.5,
    "avg_answer_relevance": 0.5,
}


def check_regression(report_path: str) -> bool:
    """
    CI gate — fails if any metric drops below threshold.
    Returns True if all metrics pass, False if any fail.
    """
    with open(report_path) as f:
        report = json.load(f)

    metrics = report["metrics"]
    passed = True

    print(f"\n=== Regression gate: {report['run_id']} ===")
    for metric, threshold in THRESHOLDS.items():
        value = metrics.get(metric, 0)
        status = "PASS" if value >= threshold else "FAIL"
        if status == "FAIL":
            passed = False
        print(f"  {metric}: {value:.4f} >= {threshold} → {status}")

    print(f"\nOverall: {'PASSED' if passed else 'FAILED'}")
    return passed


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m evaluation.regression_gate <report_path>")
        sys.exit(1)
    success = check_regression(sys.argv[1])
    sys.exit(0 if success else 1)