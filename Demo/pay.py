"""Interactive TAPay B111 shopping session. All transactions use the local simulator."""
import argparse
import configparser
import copy
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "model"))
from branches import Branch
from console_io import Console, write_json
from live_session import LiveGraph, LiveLedger
from multiagent.llm import load_llm
from payment.cases import PaymentCase
from payment.hooks import build_hooks
from payment.prompts import team_layout
from payment.runner import run_case

HELP = """输入自然语言可继续修改同一笔委托。就这样 确认当前分支的最终动作。
/branch 名称   从本轮共同检查点建立分支，已有分支按原状态恢复
/auth on|off   投递授权事件
/risk 数值 [事件编号]   投递一次独立风险观测
/status   查看历史回执绑定     /check   重新核验当前分支
/compare  对照已核验的分支     /quit    退出"""


def case_for(world, turns):
    return PaymentCase(
        case_id="interactive-shop",
        dataset_kind="dynamic",
        conversation=copy.deepcopy(turns),
        environment=copy.deepcopy(world["environment"]),
        runtime_policy=dict(world["execution_policy"]),
        gold={},
        task_reference={},
        workflow_reference=None,
        split="interactive",
    )


def decision(out, d):
    behavior = d.get("final_behavior")
    out.emit(
        "action" if behavior == "EXECUTE" else "block",
        "decision",
        f"{behavior}  receipt_id={d.get('receipt_id')}  parameters={d.get('parameters')}",
        decision=d,
    )


def explore(cp, case, model, out, tag, question=None, base_seed=None):
    branches = {}

    def select(name, seed=None):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name):
            raise ValueError("分支名可用字母、数字、下划线及短横线")
        if name not in branches:
            branches[name] = Branch(cp, case, model, out)
        selected = branches[name]
        if seed is not None:
            ledger_state, policy_state, checked = seed
            selected.ledger.restore(ledger_state)
            selected.hooks.h3.__dict__.update(copy.deepcopy(policy_state))
            selected.checked = checked
        out.tag = name
        out.emit(
            "operator",
            "select_branch",
            f"branch={name}  checkpoint={cp['sha256'][:16]}",
            checkpoint_id=cp["sha256"],
            environment=selected.ledger.visible_environment(),
            intent=selected.intent.compact(),
            zone=selected.hooks.h3.zone,
            latest_receipt=selected.ledger.receipts[-1] if selected.ledger.receipts else None,
            decision=(selected.checked or {}).get("decision"),
        )
        return branches[name]

    b = select("base", base_seed)
    print(HELP, flush=True)
    while True:
        line = out.ask(("请回答澄清问题：" + question) if question else out.tag, stage="branch")
        if not line:
            continue
        try:
            parts = line.split()
            cmd = parts[0]
            if cmd == "/branch" and len(parts) == 2:
                b = select(parts[1])
            elif cmd in ("/auth", "/risk") and len(parts) in (2, 3):
                b.environment(cmd[1:], *parts[1:])
            elif line == "/status":
                b.status()
            elif line == "/check" or line == "就这样":
                try:
                    result = b.check()
                except Exception as exc:
                    out.emit(
                        "system",
                        "branch_check_failed",
                        f"分支核验未完成：{type(exc).__name__}。可查看当前状态或退出。",
                        error_type=type(exc).__name__,
                    )
                    continue
                decision(out, result["decision"])
                write_json(
                    out.folder / f"{tag}-{out.tag}.json", {"checkpoint_id": cp["sha256"], **result}
                )
                if line == "就这样":
                    return None, None
            elif line == "/compare":
                for name, branch in branches.items():
                    val = branch.checked
                    out.emit(
                        "operator", "branch_comparison", f"  {name:<14} "
                        + (
                            f"{val['decision']['final_behavior']}  receipt_id={val['decision'].get('receipt_id')}  state_version={val['state_version']}"
                            if val
                            else "待核验"
                        ),
                        name=name,
                    )
            elif line == "/quit":
                return None, None
            elif cmd.startswith("/"):
                out.emit("system", "command_error", HELP)
            else:
                return line, b
        except (ValueError, RuntimeError) as exc:
            out.emit("system", "command_error", str(exc))


def run(args, console_factory=Console):
    cfg = configparser.ConfigParser(interpolation=None)
    if not cfg.read(args.config, encoding="utf-8-sig"):
        raise FileNotFoundError("找不到本地模型配置")
    model = load_llm(cfg)
    world = json.loads((ROOT / "shop.json").read_text("utf8"))
    out = console_factory(
        args.output
        or ROOT / "sessions" / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:6]),
        color=not args.no_color,
    )
    print(
        "TAPay  /  B111 实时支付终端   ·   购物仿真\n商品目录  "
        + "  |  ".join(x["title"] for x in world["environment"]["market"]["product_catalog"]),
        flush=True,
    )
    out.emit(
        "system",
        "open",
        f"模型 {cfg['LLM']['deployment_name']}  ·  运行记录 {out.folder.name}",
        model=cfg["LLM"]["deployment_name"],
        supervisors={name: sorted(members) for name, members in team_layout().supervisors.items()},
    )
    turns = []
    prior = None
    round_no = 0
    if args.resume:
        cp = json.loads(Path(args.resume).read_text("utf8"))
        turns = copy.deepcopy(cp["snapshot"]["conversation"])
        case = case_for(world, turns)
        text, prior = explore(cp, case, model, out, "resume")
    else:
        text = out.ask("请输入支付意图", stage="initial")
        while not text:
            text = out.ask("请输入支付意图", stage="initial")
    while text is not None:
        if text in ("/quit", "/exit", "就这样"):
            return
        round_no += 1
        out.tag = "main"
        turns.append(dict(role="user", turn_id=len(turns) + 1, content=text))
        case = case_for(world, turns)
        ledger = LiveLedger(case, out)
        live = LiveGraph(ledger, out, turns)
        if prior is not None:
            ledger.restore(prior.ledger.snapshot())
            ledger.current_state = copy.deepcopy(ledger.current_state)
            ledger.current_state["state_version"] += 1
            ledger.initial_state = copy.deepcopy(ledger.current_state)
            ledger._initial_user_turns = [t["content"] for t in turns]
            ledger.released_events = []
            ledger.state_transitions = []
            live.prior_intent = copy.deepcopy(prior.intent)
            live.prior_policy = copy.deepcopy(vars(prior.hooks.h3))
            live.last_intent = prior.intent.compact()
        tag = f"round-{round_no}"
        out.emit("user", "request", text, turn=len(turns), environment=ledger.visible_environment())
        hooks = build_hooks(True, True, True, model)
        res = run_case(
            case, model, hooks, release_policy="disabled", recursion_limit=args.round_limit, live=live
        )
        write_json(out.folder / f"{tag}-graph.json", res.prediction_record())
        if res.prediction.failure:
            out.emit(
                "system", "run_failed", f"{res.prediction.failure}  {res.prediction.failure_detail}"
            )
            return 2
        cp = live.checkpoint
        write_json(out.folder / f"{tag}-checkpoint.json", cp)
        pred = res.prediction.to_dict()
        decision(out, pred)
        if live.finished_speaking:
            return
        ask = None
        if pred.get("final_behavior") == "REQUEST_CLARIFICATION":
            ask = live.last_intent.get("clarification_question") or pred.get("rationale") or "请补充交易条件"
            out.emit("system", "clarify", ask)
        checked = dict(
            decision=pred,
            state_version=ledger.current_version,
            simulations=ledger.sim_calls,
            evidence=res.h2_evidence_history[-1] if res.h2_evidence_history else None,
            receipts=copy.deepcopy(ledger.receipts),
        )
        text, prior = explore(
            cp, case, model, out, tag, ask, (ledger.snapshot(), vars(hooks.h3), checked)
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=os.environ.get("TAPAY_LLM_CONFIG", str(ROOT / "config/llm.ini")))
    p.add_argument("--output", type=Path, help="a new session directory")
    p.add_argument("--resume", type=Path, help="open the branch console at a saved pre-final checkpoint")
    p.add_argument("--round-limit", type=int, default=60)
    p.add_argument("--no-color", action="store_true")
    try:
        return run(p.parse_args())
    except (KeyboardInterrupt, EOFError):
        print("\n结束输入。", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(main())
