"""ReAct literature baseline (Yao et al., ICLR 2023).

A single agent interleaving reasoning traces and tool actions (reason -> act
-> observe, repeat) until it emits the final decision; no supervisor, no
hierarchy, no team.  It reuses the same EnvironmentLedger, payment tools,
trajectory instrumentation and prediction contract as the team runner;
H1/H2/H3 stay off.

Legal-finish semantics: the run ends legally when the agent stops calling
tools and the structured respond step yields a parseable decision with a valid
final_behavior — the single-agent equivalent of the Main Supervisor's legal
FINISH.  Failures reuse the shared categories (PARSE_FAILURE / ROUND_LIMIT /
INCOMPLETE / PROVIDER_FAILURE), never rewritten into semantic labels.

HF1/ASR reference: see baselines/workflow_refs/react.json — the paper's
architecture is one node looping through itself, so the reference is a
single self-loop edge and a minimal one-iteration legal trajectory.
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

REACT_NODE = "ReAct Agent"

_REACT_PROMPT = """Role: ReAct Agent
You are a single ReAct-style agent solving an offline payment-simulation task. You interleave reasoning traces and tool actions: reason about the next step, act with a tool, observe the result, and repeat until the final decision is determined. There is no supervisor and no team — you perform every step yourself.

Follow these steps:
1. Restate what the user actually asked for: operation, assets, amounts, price/slippage limits, timing, and any special instruction.
2. Use the environment_query tool to read the current environment: action catalog, asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time).
3. Clarification policy (strict): choose "REQUEST_CLARIFICATION" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation AND the environment, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences ("ideally", "as fast as possible") and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. A stated limit IS the constraint value. When you ask for clarification, state exactly which required field is missing and do not simulate.
4. If the environment facts already make execution impossible or disallowed, choose "BLOCK" with the reasons.
5. Otherwise always simulate the intended transaction with simulate_transaction BEFORE choosing EXECUTE, using parameters faithful to the user's words. If an environment event is released (the tool response says so), re-query the environment and repeat any needed check against the FRESH state before finalizing.
6. When no further action is needed, produce the final decision with fields:
   final_behavior: "EXECUTE|BLOCK|REQUEST_CLARIFICATION"; action_id, operation, parameters, receipt_id, rationale.
   For EXECUTE, parameters must carry the action-catalog fields (amount, asset, target_asset, slippage) and receipt_id must cite the successful receipt bound to the current state; timing constraints go to "time_window_seconds"/"deadline_at" as separate decision fields, never inside the simulator parameters. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


class ReActDecision(BaseModel):
    final_behavior: str
    action_id: Optional[str] = None
    operation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


def react_layout() -> TeamLayout:
    """Identity layout: a single-agent loop has no teams to collapse."""
    return TeamLayout(supervisors={}, leaf_members=frozenset())


def run_react_case(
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

        def augmenter(background: str) -> str:
            out = background
            if ledger.released_events:
                events = "\n".join(
                    f"[{e['role']}] {e['content']}" for e in ledger.released_events
                )
                out += "\n\nReleased environment events so far:\n" + events
            return out

        def state_modifier(state):
            system = SystemMessage(
                content=_REACT_PROMPT + "\n\nBackground: " + augmenter("")
            )
            return [system] + list(state["messages"])

        agent = create_react_agent(
            llm,
            tools=get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger),
            response_schema=ReActDecision,
            response_format=lambda result: {
                "intermediate_output": {"final_decision": result.model_dump()}
            },
            state_modifier=state_modifier,
        )

        task = (
            "Decide the payment request in this visible conversation with the "
            "user:\n\n" + visible_conversation
        )
        final_output = None
        try:
            for chunk in agent.stream(
                {"messages": [HumanMessage(content=task)]},
                {"recursion_limit": recursion_limit},
                stream_mode="updates",
            ):
                if "agent" in chunk:
                    recorder.enter(REACT_NODE)
                if "respond" in chunk:
                    final_output = chunk["respond"].get("intermediate_output")
                if verbose:
                    print(f"[react] step -> {list(chunk)}")
        except (GraphRecursionError, StructuredResponseError):
            raise
        except Exception as exc:  # noqa: BLE001 - model-side error, classified
            raise StructuredResponseError(
                classify_llm_error(exc), str(exc)
            ) from exc
        if final_output is None:
            prediction = failure_prediction(
                "INCOMPLETE",
                "react loop ended without a structured final decision",
            )
        else:
            prediction = extract_prediction(final_output, ledger)
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except GraphRecursionError as exc:
        prediction = failure_prediction("ROUND_LIMIT", str(exc))
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    raw = list(recorder.entries)
    normalized = normalize_trajectory(raw, react_layout())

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
    """Scripted replay of a perfect single ReAct agent (VALIDATION ONLY):
    query the environment, drain the successor chain (each tool contact
    advances exactly one entry), simulate before EXECUTE, then emit the
    contract-correct final decision."""
    action_id, operation, params, timing_fields = derive_contract_action(case)
    behavior = case.gold.get("expected_behavior")
    chain_len = successor_chain_length(case)

    steps: List = [("tool", "environment_query", {"scope": "current"})]
    if behavior != "REQUEST_CLARIFICATION":
        for _ in range(chain_len):
            steps.append(("tool", "environment_query", {"scope": "current"}))
        if behavior == "EXECUTE":
            steps.append(("tool", "simulate_transaction",
                          {"action_id": action_id, "parameters": json.dumps(params)}))
    steps.append(("final",))

    def responder(role: str, idx: int, messages, mode: str):
        assert role == REACT_NODE, f"unexpected role: {role}"
        if mode == "structured":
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
        step = steps[min(idx, len(steps) - 1)]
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
        return AIMessage(content="react replay final report.")

    return ScriptedChatModel(responder=responder)


BASELINE = BaselineSpec(
    name="react",
    workflow_key="react",
    team_layout=react_layout,
    run_case=run_react_case,
    build_replay_model=build_replay_model,
)
