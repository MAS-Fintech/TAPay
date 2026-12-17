"""Reproduce a risk crossing and a chain-end recovery from two DeFi cases."""

import argparse
import copy
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_dataset_v4 import ensure_chain_end_executable
from scripts.dataset_v4.operators import op_p5_event_inject


def load(relative_path):
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write the event details to a JSON file")
    args = parser.parse_args()
    seed = load("configs/generator_defaults.json")["seed"]
    base = load("examples/static_base.json")
    reference = load("examples/risk_recovery_reference.json")

    # Select the event explicitly and check the risk written to the new state.
    crossed, crossing_log = op_p5_event_inject(base, random.Random(seed), event="risk_cross")
    market = base["runtime"]["environment"]["market"]
    states = crossed["runtime"]["environment"]["successor_state"]
    risk = states[-1]["market_delta"]["risk_score"]
    if risk != round(market.get("risk_threshold", 0.6) + 0.05, 4):
        raise RuntimeError("Unexpected risk after the crossing event")

    # Remove the archived recovery value, then reconstruct it from the chain.
    restored = copy.deepcopy(reference)
    final_delta = restored["runtime"]["environment"]["successor_state"][-1]["market_delta"]
    final_delta.pop("risk_score")
    recovery_log = []
    ensure_chain_end_executable(restored, recovery_log)
    if restored != reference:
        raise RuntimeError("The restored case differs from the archived case")

    report = {
        "seed": seed,
        "crossing_base_case_id": base["case_id"],
        "crossing_initial_risk": market["risk_score"],
        "crossing_successor_states": states,
        "crossing_log": crossing_log,
        "recovery_reference_case_id": reference["case_id"],
        "recovery_value": final_delta["risk_score"],
        "recovery_log": recovery_log,
        "recovery_matches_archived_example": True,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out is None:
        print(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"Crossing: {risk}, recovery: {final_delta['risk_score']}, archived case matched")


if __name__ == "__main__":
    main()
