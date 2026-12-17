"""Run external baselines from the repository root with python -m baselines."""

import argparse
import configparser
import importlib
import json
import multiprocessing
import sys
import time
from contextlib import closing
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))

from multiagent.llm import load_llm
from payment.cases import load_cases
from payment.hooks import build_hooks
from payment.prediction import failure_prediction
from payment.runner import CaseResult
from scoring.report import aggregate
from scoring.rq2_metrics import per_case_metrics

CONFIG = json.loads((HERE / "baseline_configs.json").read_text(encoding="utf-8"))
COMMON = CONFIG["common"]


def specification(name):
    return importlib.import_module(f"baselines.{name}").BASELINE


def run_case(name, case, model):
    return specification(name).run_case(
        deepcopy(case), model, build_hooks(False, False, False, llm=model),
        release_policy=COMMON["release_policy"],
        recursion_limit=COMMON["recursion_limit"],
    )


def api_worker(pipe, name, case, llm_path):
    with pipe:
        config = configparser.ConfigParser(interpolation=None)
        with llm_path.open(encoding="utf-8-sig") as src:
            config.read_file(src)
        model = load_llm(config)
        pipe.send("ready")
        pipe.send(run_case(name, case, model))


def timeout_result(case, category, elapsed):
    return CaseResult(
        case_id=case.case_id, prediction=failure_prediction(category, "Time limit exceeded"),
        raw_trajectory=[], agent_trajectory=[], handoff_sequence=[], receipts=[],
        tool_log=[], released_events=[], final_state_version=0, sim_calls=0, wall_seconds=elapsed,
    )


def api_case(name, case, llm_path):
    # Bound each live call graph in its own process, including hung SDK requests.
    ctx = multiprocessing.get_context("spawn")
    reader, writer = ctx.Pipe(duplex=False)
    start = time.monotonic()
    deadline = start + COMMON["process_timeout_seconds"]
    worker = ctx.Process(target=api_worker, args=(writer, name, case, llm_path))
    worker.start()
    writer.close()
    try:
        with closing(reader):
            if not reader.poll(max(0, deadline - time.monotonic())):
                return timeout_result(case, "PROCESS_TIMEOUT", time.monotonic() - start)
            if reader.recv() != "ready":
                raise RuntimeError("Failed to initialize the model")
            case_end = time.monotonic() + COMMON["case_timeout_seconds"]
            if not reader.poll(max(0, min(deadline, case_end) - time.monotonic())):
                category = "CASE_TIMEOUT" if case_end < deadline else "PROCESS_TIMEOUT"
                return timeout_result(case, category, time.monotonic() - start)
            result = reader.recv()
            worker.join(timeout=2)
            return result
    except EOFError as exc:
        raise RuntimeError(f"Worker exited without a result for {name} / {case.case_id}") from exc
    finally:
        if worker.is_alive():
            worker.kill()
        worker.join()
        worker.close()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_round(args, name, index, cases):
    spec = specification(name)
    reference = json.loads((HERE / "workflow_refs" / f"{name}.json").read_text(encoding="utf-8"))
    folder = args.output / name / f"round-{index:02d}"
    folder.mkdir(parents=True)
    metrics = []
    with (folder / "predictions.jsonl").open("x", encoding="utf-8") as predictions, \
            (folder / "metrics_per_case.jsonl").open("x", encoding="utf-8") as scores:
        for case in cases:
            if args.mock:
                result = run_case(name, case, spec.build_replay_model(case))
            else:
                result = api_case(name, case, args.config_llm)
            record = result.prediction_record()
            record["raw_trajectory"] = result.raw_trajectory
            print(json.dumps(record, ensure_ascii=False), file=predictions, flush=True)
            # Score after inference. An explicit case-level workflow takes precedence.
            target = deepcopy(case)
            target.workflow_reference = dict(target.workflow_reference or {})
            target.workflow_reference.setdefault(spec.workflow_key, reference)
            row = per_case_metrics(target, result, workflow_key=spec.workflow_key)
            print(json.dumps(row, ensure_ascii=False), file=scores, flush=True)
            metrics.append(row)
    summary = aggregate(metrics)
    summary.update(method=name, round=index, mock=args.mock)
    save(folder / "metrics_summary.json", summary)
    failed = sum(row["failure"] is not None for row in metrics)
    print(f"{name} round {index}: {len(cases)} tasks, {failed} runtime failures", flush=True)


def main():
    methods = list(CONFIG["methods"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=methods + ["all"])
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New results directory")
    parser.add_argument("--config-llm", type=Path, default=ROOT / "config/llm.ini")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--case-id", action="append", help="Select an ID. Repeat to select more.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mock", action="store_true", help="Scripted offline replay")
    args = parser.parse_args()
    if args.rounds < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--rounds and --limit must be positive")
    if not args.mock and not args.config_llm.is_file():
        parser.error("Provide --config-llm or create config/llm.ini from config/llm.example.ini")
    if args.output.exists():
        parser.error("Choose a new output directory")
    cases = load_cases(str(args.input))
    if args.split != "all":
        cases = [c for c in cases if c.split == args.split]
    if args.case_id:
        wanted = set(args.case_id)
        cases = [c for c in cases if c.case_id in wanted]
        if {c.case_id for c in cases} != wanted:
            parser.error("At least one requested case ID is missing from the selected split")
    cases = cases[:args.limit]
    if not cases or len({c.case_id for c in cases}) != len(cases):
        parser.error("Selection must contain distinct tasks and cannot be empty")
    names = methods if args.method == "all" else [args.method]
    args.output.mkdir(parents=True)
    save(args.output / "run.json", {
        "methods": names, "rounds": args.rounds, "mock": args.mock,
        "dataset": args.input.name, "case_ids": [c.case_id for c in cases],
        "recursion_limit": COMMON["recursion_limit"], "release_policy": COMMON["release_policy"],
    })
    for name in names:
        for index in range(1, args.rounds + 1):
            run_round(args, name, index, cases)
