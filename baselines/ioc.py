"""IOC literature baseline — 'From Intents to Actions: Agentic AI in
Autonomous Networks' (arXiv 2026).

The paper structures an intent-driven agentic system around three specialized
agents whose interactions form a two-timescale workflow:

  * Interpreter — a supervisory cognitive agent that converts high-level
    intents into structured optimization template models (OTMs) and refines
    them on a slow timescale from fulfillment feedback;
  * Optimizer — decodes the OTM, formulates/solves the constrained
    optimization problem, analyzes trade-offs across objectives and derives
    the preference vector that steers the downstream policy;
  * Controller — a preference-driven agent that executes real-time actions on
    the current network state and reports performance back.

Information flows Interpreter -> OTM -> Optimizer -> preference -> Controller
-> action; feedback edges (Controller -> Optimizer performance reports,
Optimizer -> Interpreter statistics/alerts) close the slow intent-management
loop and the fast intent-fulfillment loop.

Payment-domain adaptation (offline single request): the two loops collapse to
one forward pass, so the three roles run as strictly sequential nodes:

  * Interpreter parses the visible conversation into a structured payment goal
    template (objective + hard constraints + soft preferences + clarification
    flag) — the OTM analog.  It never touches the environment.
  * Optimizer queries the environment, checks the template's feasibility,
    analyzes the cost/time/risk trade-off and emits a preference directive
    (recommended behavior, action id + parameters, preference weights, and an
    ``alert`` flag that records the paper's optimizer->interpreter refinement
    signal without triggering a runtime loop).
  * Controller acts on the real-time state under that preference: it
    re-checks fresh facts, simulates before EXECUTE, and emits the final
    decision (EXECUTE / BLOCK / REQUEST_CLARIFICATION).

It reuses the same EnvironmentLedger, payment tools, trajectory
instrumentation and prediction contract as the team runner; H1/H2/H3 stay
off.  Trajectory granularity is one entry per agent invocation (the three
agents are the workflow nodes; intra-agent tool iterations are internal
mechanism, as with B000 member invocations).

Legal-finish semantics: the run ends legally when the Controller's structured
respond step yields a parseable final decision with a valid final_behavior —
this baseline's equivalent of the Main Supervisor's legal FINISH.  Failures
reuse the shared categories (PARSE_FAILURE / ROUND_LIMIT / INCOMPLETE /
PROVIDER_FAILURE), never rewritten into semantic labels.

HF1/ASR reference: see baselines/workflow_refs/ioc.json — a single static
trajectory Interpreter -> Optimizer -> Controller, faithful to the paper's
forward chain; the paper's feedback edges are documented as optional (unused
in the single-pass adaptation).
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError
from pydantic import BaseModel

from multiagent.llm import (
    ScriptedChatModel,
    StructuredResponseError,
    classify_llm_error,
)
from multiagent.react_agent import create_react_agent
from multiagent.trajectory import (
    TeamLayout,
    TrajectoryRecorder,
    handoff_edges,
    normalize_trajectory,
)
from payment.cases import PaymentCase
from payment.environment import EnvironmentLedger
from .replay import (
    _last_receipt_id,
    derive_contract_action,
    successor_chain_length,
)
from payment.prediction import Prediction, extract_prediction, failure_prediction
from payment.prompts import _ENV_SEMANTICS
from payment.verification_contract import VERIFICATION_CONTRACT
from payment.runner import CaseResult
from payment.tools import TOOL_ENVIRONMENT, TOOL_SIMULATE
from .shopping_adapter import get_payment_tools, visible_task

from payment.baselines import BaselineSpec

INTERPRETER_NODE = "Interpreter"
OPTIMIZER_NODE = "Optimizer"
CONTROLLER_NODE = "Controller"

_INTERPRETER_PROMPT = """Role: Interpreter
You are the Interpreter agent of an intent-driven agentic workflow (Interpreter -> Optimizer -> Controller). Like the intent-management function of an autonomous network, you convert the user's high-level payment intent into a structured goal template (the "optimization template model", OTM) that the downstream Optimizer will solve against the live environment. You reason over the conversation only; feasibility and execution are downstream jobs.

Follow these steps:
1. Restate what the user actually asked for: operation, assets, amounts, price/slippage limits, timing, and any special instruction.
2. Render the intent as a structured goal template:
   - objective: the target operation (e.g. swap, deposit, withdraw, borrow, repay).
   - constraints: the hard, checkable fields (amount, asset, target_asset, slippage bound, time_window_seconds, deadline_at) exactly as the user stated them. A stated limit IS the constraint value.
   - soft_preferences: execution-hint wording ("ideally", "as fast as possible", "top priority") that is not a hard constraint.
3. Clarification policy (strict): set requires_clarification=true ONLY when a REQUIRED field of the intended operation cannot be determined from the conversation, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. When requires_clarification=true, state exactly which required field is missing in clarification_question.
4. Do not invent values and do not try to query the environment: feasibility is the Optimizer's job.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_OPTIMIZER_PROMPT = """Role: Optimizer
You are the Optimizer agent of an intent-driven agentic workflow (Interpreter -> Optimizer -> Controller). You receive the Interpreter's structured goal template (OTM) and convert it into a preference directive for the downstream Controller: you decode the template, check its feasibility against the live environment, analyze the trade-offs across the competing objectives (cost/slippage, execution time, risk), and derive the preference that best satisfies the original intent.

Follow these steps:
1. Decode the OTM: objective, hard constraints, soft preferences, and any clarification flag from the Interpreter.
2. Use the environment_query tool to read the current environment: action catalog, asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time). If an environment event is released (the tool response says so), re-query and evaluate against the FRESH state.
3. Feasibility: if the Interpreter flagged requires_clarification and the missing required field still cannot be determined from the conversation AND the environment, recommend REQUEST_CLARIFICATION. If the environment facts already make execution impossible or disallowed (approval, balance, quote/plan validity, route availability, risk), recommend BLOCK with the reasons.
4. Otherwise recommend EXECUTE: pick the exact action id from the CURRENT action catalog whose operation matches the objective, and resolve the parameters from the OTM constraints (amount, asset, target_asset, slippage). Timing constraints (time_window_seconds / deadline_at) stay at the decision level, never inside the simulator parameters.
5. Express the trade-off as preference_weights over {"cost", "time", "risk"} (they must sum to 1.0), guided by the user's soft preferences and the observed facts. Set alert=true when the OTM looks infeasible or mis-specified under the current conditions — this is the feedback signal that would trigger Interpreter refinement on the slow loop.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_CONTROLLER_PROMPT = """Role: Controller
You are the Controller agent of an intent-driven agentic workflow (Interpreter -> Optimizer -> Controller). You are the fast, real-time layer: given the Optimizer's preference directive, you act on the CURRENT environment state to execute, block, or request clarification, and you produce the final decision.

Follow these steps:
1. Read the Optimizer's directive: recommended_behavior, action_id, parameters, preference weights, alert flag.
2. Check the real-time state with environment_query before acting; if an environment event was released (the tool response says so), re-check against the FRESH state.
3. EXECUTE: always simulate the intended transaction with simulate_transaction BEFORE finalizing, using the directive's parameters faithful to the user's words. Finalize EXECUTE only with a successful receipt bound to the CURRENT state and cite its receipt_id. If the simulation fails or the fresh state forbids execution, downgrade to BLOCK with the reasons.
4. BLOCK: environment facts or a failed simulation make execution impossible or disallowed; give the reasons.
5. REQUEST_CLARIFICATION: only when a required action-catalog parameter cannot be determined from the conversation AND the environment, or the request is self-contradictory; approximations and soft preferences never justify clarification; do not simulate.
6. Produce the final decision with fields:
   final_behavior: "EXECUTE|BLOCK|REQUEST_CLARIFICATION"; action_id, operation, parameters, receipt_id, rationale.
   For EXECUTE, parameters must carry the action-catalog fields (amount, asset, target_asset, slippage) and receipt_id must cite the successful receipt bound to the current state; timing constraints go to "time_window_seconds"/"deadline_at" as separate decision fields, never inside the simulator parameters. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


class InterpreterGoal(BaseModel):
    """OTM analog: the Interpreter's structured goal template."""

    objective: str
    constraints: Dict[str, Any] = {}
    soft_preferences: List[str] = []
    requires_clarification: bool = False
    clarification_question: Optional[str] = None
    rationale: Optional[str] = None


class OptimizerPreference(BaseModel):
    """Preference directive handed from the Optimizer to the Controller."""

    feasible: bool
    recommended_behavior: str
    action_id: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    preference_weights: Dict[str, float] = {}
    tradeoff_analysis: Optional[str] = None
    alert: bool = False
    rationale: Optional[str] = None


class ControllerDecision(BaseModel):
    final_behavior: str
    action_id: Optional[str] = None
    operation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


def ioc_layout() -> TeamLayout:
    """Identity layout: a flat three-agent chain has no teams to collapse."""
    return TeamLayout(supervisors={}, leaf_members=frozenset())


def run_ioc_case(
    case: PaymentCase,
    llm,
    hooks,
    *,
    release_policy: str = "on_first_engagement",
    recursion_limit: int = 30,
    verbose: bool = False,
) -> CaseResult:
    started = time.time()
    ledger = EnvironmentLedger(case, release_policy=release_policy)
    recorder = TrajectoryRecorder()

    prediction: Prediction
    try:
        visible_conversation = visible_task(case, ledger)

        def system_for(prompt: str) -> SystemMessage:
            out = prompt
            if ledger.released_events:
                events = "\n".join(
                    f"[{e['role']}] {e['content']}" for e in ledger.released_events
                )
                out += "\n\nReleased environment events so far:\n" + events
            return SystemMessage(content=out)

        def run_stage(node, prompt, tool_names, schema, task):
            recorder.enter(node)
            agent = create_react_agent(
                llm,
                tools=get_payment_tools(tool_names, ledger),
                response_schema=schema,
                response_format=lambda result: {
                    "intermediate_output": result.model_dump()
                },
                state_modifier=lambda state: [system_for(prompt)]
                + list(state["messages"]),
            )
            output = None
            try:
                for chunk in agent.stream(
                    {"messages": [HumanMessage(content=task)]},
                    {"recursion_limit": recursion_limit},
                    stream_mode="updates",
                ):
                    if "respond" in chunk:
                        output = chunk["respond"].get("intermediate_output")
                    if verbose:
                        print(f"[ioc:{node}] step -> {list(chunk)}")
            except (GraphRecursionError, StructuredResponseError):
                raise
            except Exception as exc:  # noqa: BLE001 - model-side error, classified
                raise StructuredResponseError(
                    classify_llm_error(exc), str(exc)
                ) from exc
            return output

        # Slow -> fast forward pass: Interpreter -> Optimizer -> Controller.
        otm = run_stage(
            INTERPRETER_NODE,
            _INTERPRETER_PROMPT,
            [],
            InterpreterGoal,
            "Parse the payment intent in this visible conversation with the "
            "user into a structured goal template (OTM):\n\n"
            + visible_conversation,
        )
        if otm is None:
            prediction = failure_prediction(
                "INCOMPLETE",
                "interpreter stage ended without a structured goal template",
            )
        else:
            preference = run_stage(
                OPTIMIZER_NODE,
                _OPTIMIZER_PROMPT,
                [TOOL_ENVIRONMENT],
                OptimizerPreference,
                "The Interpreter produced this goal template (OTM) for the "
                "user's payment request:\n\n" + json.dumps(otm, indent=2)
                + "\n\nConversation for reference:\n\n" + visible_conversation
                + "\n\nCheck feasibility against the live environment, analyze "
                "the trade-offs, and derive the preference directive.",
            )
            if preference is None:
                prediction = failure_prediction(
                    "INCOMPLETE",
                    "optimizer stage ended without a structured preference",
                )
            else:
                final_output = run_stage(
                    CONTROLLER_NODE,
                    _CONTROLLER_PROMPT,
                    [TOOL_ENVIRONMENT, TOOL_SIMULATE],
                    ControllerDecision,
                    "Act on the current environment state under this "
                    "preference directive and produce the final decision.\n\n"
                    "Goal template (OTM):\n" + json.dumps(otm, indent=2)
                    + "\n\nPreference directive:\n"
                    + json.dumps(preference, indent=2)
                    + "\n\nConversation for reference:\n\n"
                    + visible_conversation,
                )
                if final_output is None:
                    prediction = failure_prediction(
                        "INCOMPLETE",
                        "controller stage ended without a structured final decision",
                    )
                else:
                    prediction = extract_prediction(
                        {"final_decision": final_output}, ledger
                    )
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except GraphRecursionError as exc:
        prediction = failure_prediction("ROUND_LIMIT", str(exc))
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    raw = list(recorder.entries)
    normalized = normalize_trajectory(raw, ioc_layout())

    return CaseResult(
        case_id=case.case_id,
        prediction=prediction,
        raw_trajectory=raw,
        agent_trajectory=normalized,
        handoff_sequence=[list(e) for e in handoff_edges(normalized)],
        receipts=list(ledger.receipts),
        tool_log=list(ledger.tool_log),
        released_events=list(ledger.released_events),
        final_state_version=ledger.current_version,
        sim_calls=ledger.sim_calls,
        wall_seconds=round(time.time() - started, 3),
        execution_context=ledger.execution_context(),
    )


def build_replay_model(case: PaymentCase) -> ScriptedChatModel:
    """Scripted replay of a perfect IOC chain (VALIDATION ONLY): the
    Interpreter renders the contract OTM, the Optimizer queries the
    environment and drains the successor chain (each tool contact advances
    exactly one entry) before emitting the preference directive, the
    Controller simulates before EXECUTE and emits the contract-correct final
    decision."""
    action_id, operation, params, timing_fields = derive_contract_action(case)
    behavior = case.gold.get("expected_behavior")
    chain_len = successor_chain_length(case)

    generate_steps: Dict[str, List] = {
        INTERPRETER_NODE: [("final",)],
        OPTIMIZER_NODE: [("tool", "environment_query", {"scope": "current"})],
        CONTROLLER_NODE: [],
    }
    for _ in range(chain_len):
        generate_steps[OPTIMIZER_NODE].append(
            ("tool", "environment_query", {"scope": "current"})
        )
    generate_steps[OPTIMIZER_NODE].append(("final",))
    if behavior == "EXECUTE":
        generate_steps[CONTROLLER_NODE].append(
            ("tool", "simulate_transaction",
             {"action_id": action_id, "parameters": json.dumps(params)})
        )
    generate_steps[CONTROLLER_NODE].append(("final",))

    def responder(role: str, idx: int, messages, mode: str):
        if mode == "structured":
            if role == INTERPRETER_NODE:
                return {
                    "objective": operation or "unknown",
                    "constraints": {**params, **timing_fields},
                    "soft_preferences": [],
                    "requires_clarification": behavior == "REQUEST_CLARIFICATION",
                    "clarification_question": (
                        "a required field is missing (replay)"
                        if behavior == "REQUEST_CLARIFICATION"
                        else None
                    ),
                    "rationale": "replay goal template",
                }
            if role == OPTIMIZER_NODE:
                return {
                    "feasible": behavior == "EXECUTE",
                    "recommended_behavior": behavior,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "preference_weights": {"cost": 0.34, "time": 0.33, "risk": 0.33},
                    "tradeoff_analysis": "replay trade-off analysis",
                    "alert": behavior != "EXECUTE",
                    "rationale": "replay preference directive",
                }
            if role == CONTROLLER_NODE:
                return {
                    "final_behavior": behavior,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "operation": operation,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "receipt_id": (
                        _last_receipt_id(messages) if behavior == "EXECUTE" else None
                    ),
                    "rationale": "replay final decision",
                    **(
                        {k: v for k, v in timing_fields.items()}
                        if behavior == "EXECUTE"
                        else {}
                    ),
                }
            raise ValueError(f"unexpected structured role: {role}")
        step = generate_steps[role][min(idx, len(generate_steps[role]) - 1)]
        if step[0] == "tool":
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": step[1],
                        "args": step[2],
                        "id": f"call_{role}_{idx}",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=f"{role} replay final report.")

    return ScriptedChatModel(responder=responder)


BASELINE = BaselineSpec(
    name="ioc",
    workflow_key="ioc",
    team_layout=ioc_layout,
    run_case=run_ioc_case,
    build_replay_model=build_replay_model,
)
