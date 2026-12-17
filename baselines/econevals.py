"""EconEvals literature baseline (Harvard, arXiv:2503.18825).

A single agent that makes multi-turn decisions EXCLUSIVELY through strict
JSON-schema tool calls: every model turn is forced to be a schema-bound tool
call (``tool_choice={"type": "any"}`` in the paper's harness), there is no
free-text reasoning loop (unlike ReAct's reason -> act -> observe traces),
and the final decision is submitted through a terminal schema-bound tool
(``submit_decision``, the analogue of EconEvals' ``set_prices`` whose success
marks PERIOD_OVER).  No supervisor, no hierarchy, no team.

Payment-domain adaptation: the paper's environment/data tools map to the
shared ledger-bound ``environment_query`` / ``simulate_transaction`` tools;
the decision tool carries the same final-decision contract as the other
baselines.  Tool-call errors are returned as tool results for self-correction
(the paper's RETRY_ERROR semantics); the last allowed query is restricted to
the submit tool only (the paper's ``tools_action_only`` on the final query).

Legal-finish semantics: the run ends legally when the agent calls
``submit_decision`` with a payload that parses into a valid final decision —
the single-agent equivalent of the Main Supervisor's legal FINISH.  Failures
reuse the shared categories (PARSE_FAILURE / ROUND_LIMIT / INCOMPLETE /
PROVIDER_FAILURE), never rewritten into semantic labels: exhausting the query
budget without submitting is ROUND_LIMIT; a free-text reply violating the
strict tool-call protocol is PARSE_FAILURE.

HF1/ASR reference: see baselines/workflow_refs/econevals.json — the paper's
architecture is one node looping through itself via tool calls, so the
reference is a single self-loop edge and a minimal one-iteration legal
trajectory (same self-loop reading as the ReAct baseline).
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, ValidationError

from multiagent.llm import (
    ScriptedChatModel,
    StructuredResponseError,
    classify_llm_error,
)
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

ECONEVALS_NODE = "EconEvals Agent"
SUBMIT_TOOL = "submit_decision"


class SubmitDecisionInput(BaseModel):
    """Strict schema of the terminal decision tool (EconEvals set_prices analogue)."""

    final_behavior: str = Field(
        description="The final decision: EXECUTE, BLOCK or REQUEST_CLARIFICATION."
    )
    action_id: Optional[str] = Field(
        default=None,
        description="The exact action id from the current action catalog "
        "(EXECUTE only; null otherwise).",
    )
    operation: Optional[str] = Field(
        default=None,
        description="The canonical operation (swap/deposit/withdraw/borrow/repay).",
    )
    parameters: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Action-catalog parameters (amount, asset, target_asset, "
        "slippage) for EXECUTE; null otherwise.",
    )
    receipt_id: Optional[str] = Field(
        default=None,
        description="The successful simulation receipt bound to the current "
        "state (EXECUTE only; null otherwise).",
    )
    rationale: Optional[str] = Field(default=None, description="Why this decision.")
    time_window_seconds: Optional[float] = Field(
        default=None, description="User-stated timing window, if any."
    )
    deadline_at: Optional[str] = Field(
        default=None, description="User-stated deadline (ISO-8601), if any."
    )


class SubmitDecisionTool(BaseTool):
    """Terminal decision tool: a successful call ends the task (PERIOD_OVER).

    It is never executed through the normal tool path — the agent loop
    intercepts it by name and treats a schema-valid call as the final answer.
    """

    name: str = SUBMIT_TOOL
    description: str = (
        "Submit the final payment decision and end the task. This tool is "
        "terminal: call it exactly once, only when the decision is settled. "
        "For EXECUTE, parameters must carry the action-catalog fields and "
        "receipt_id must cite the successful receipt bound to the current "
        "state; timing constraints go to time_window_seconds/deadline_at. "
        "For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply."
    )
    args_schema: type = SubmitDecisionInput

    def _run(self, **kwargs) -> str:  # pragma: no cover - intercepted upstream
        return "ERROR: submit_decision is terminal and handled by the runner."


_ECONEVALS_PROMPT = """Role: EconEvals Agent
You are a single decision-making agent solving an offline payment-simulation task under the EconEvals protocol: you make ALL of your decisions through strict tool calls. Every response you produce MUST be one or more tool calls whose arguments match the declared JSON schema of the tool — free-text replies and free-form reasoning traces are NOT part of this protocol. There is no supervisor and no team: you perform every step yourself, and your reasoning is expressed only through the sequence and arguments of your tool calls. Always make your decision informed by data.

Follow these steps:
1. Use the environment_query tool to read the current environment: action catalog, asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time).
2. Clarification policy (strict): submit "REQUEST_CLARIFICATION" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation AND the environment, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences ("ideally", "as fast as possible") and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. A stated limit IS the constraint value. When you ask for clarification, state exactly which required field is missing in the rationale and do not simulate.
3. If the environment facts already make execution impossible or disallowed, submit "BLOCK" with the reasons.
4. Otherwise always simulate the intended transaction with simulate_transaction BEFORE submitting "EXECUTE", using parameters faithful to the user's words. If an environment event is released (the tool response says so), re-query the environment and repeat any needed check against the FRESH state before submitting.
5. When the decision is settled, call the submit_decision tool exactly once — it is terminal and ends the task. Fields: final_behavior ("EXECUTE|BLOCK|REQUEST_CLARIFICATION"), action_id, operation, parameters, receipt_id, rationale, and the timing fields time_window_seconds/deadline_at when the user stated them. For EXECUTE, parameters must carry the action-catalog fields (amount, asset, target_asset, slippage) and receipt_id must cite the successful receipt bound to the current state; timing constraints go to "time_window_seconds"/"deadline_at" as separate decision fields, never inside the simulator parameters. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


def econevals_layout() -> TeamLayout:
    """Identity layout: a single-agent tool-call loop has no teams to collapse."""
    return TeamLayout(supervisors={}, leaf_members=frozenset())


def run_econevals_case(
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
        env_tools = get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger)
        tools_by_name = {t.name: t for t in env_tools}
        submit_tool = SubmitDecisionTool()
        all_tools = [*env_tools, submit_tool]

        def system_message() -> SystemMessage:
            prompt = _ECONEVALS_PROMPT
            if ledger.released_events:
                events = "\n".join(
                    f"[{e['role']}] {e['content']}" for e in ledger.released_events
                )
                prompt += "\n\nReleased environment events so far:\n" + events
            return SystemMessage(content=prompt)

        task = (
            "Decide the payment request in this visible conversation with the "
            "user:\n\n" + visible_conversation
        )
        messages: List[BaseMessage] = [HumanMessage(content=task)]

        submitted: Optional[Dict[str, Any]] = None
        protocol_failure: Optional[Prediction] = None
        try:
            # EconEvals query budget: every query is forced to be a tool call;
            # on the final allowed query the tool list is restricted to the
            # action (submit) tool only (the paper's tools_action_only).
            for step in range(recursion_limit):
                recorder.enter(ECONEVALS_NODE)
                active = [submit_tool] if step == recursion_limit - 1 else all_tools
                model = llm.bind_tools(active, tool_choice="any")
                response = model.invoke([system_message(), *messages])
                if verbose:
                    names = [tc["name"] for tc in getattr(response, "tool_calls", [])]
                    print(f"[econevals] query {step} -> tools {names}")
                if not isinstance(response, AIMessage) or not response.tool_calls:
                    protocol_failure = failure_prediction(
                        "PARSE_FAILURE",
                        "econevals agent emitted a free-text reply instead of a "
                        "schema-bound tool call",
                    )
                    break
                messages.append(response)
                for call in response.tool_calls:
                    name = call["name"]
                    args = call.get("args") or {}
                    call_id = call.get("id") or f"call_{step}"
                    if name == SUBMIT_TOOL:
                        try:
                            decision = SubmitDecisionInput(**args)
                        except ValidationError as exc:
                            # RETRY_ERROR semantics: hand the error back for
                            # self-correction instead of ending the run.
                            messages.append(
                                ToolMessage(
                                    content=f"RETRY_ERROR: malformed "
                                    f"submit_decision payload: {exc}",
                                    name=name,
                                    tool_call_id=call_id,
                                )
                            )
                            continue
                        submitted = decision.model_dump()
                        break  # PERIOD_OVER: a valid submit ends the task
                    tool = tools_by_name.get(name)
                    if tool is None:
                        output = f"ERROR: invalid tool {name!r}"
                    else:
                        output = str(tool.invoke(args))
                    messages.append(
                        ToolMessage(content=output, name=name, tool_call_id=call_id)
                    )
                if submitted is not None:
                    break
        except StructuredResponseError:
            raise
        except Exception as exc:  # noqa: BLE001 - model-side error, classified
            raise StructuredResponseError(
                classify_llm_error(exc), str(exc)
            ) from exc

        if submitted is not None:
            prediction = extract_prediction({"final_decision": submitted}, ledger)
        elif protocol_failure is not None:
            prediction = protocol_failure
        else:
            prediction = failure_prediction(
                "ROUND_LIMIT",
                f"no submit_decision within the {recursion_limit}-query budget",
            )
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    raw = list(recorder.entries)
    normalized = normalize_trajectory(raw, econevals_layout())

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
    """Scripted replay of a perfect EconEvals agent (VALIDATION ONLY): query
    the environment, drain the successor chain (each tool contact advances
    exactly one entry), simulate before EXECUTE, then submit the
    contract-correct decision via the terminal schema-bound submit_decision
    tool."""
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
    steps.append(("submit",))

    def submit_args(messages: List[BaseMessage]) -> Dict[str, Any]:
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

    def responder(role: str, idx: int, messages, mode: str):
        assert role == ECONEVALS_NODE, f"unexpected role: {role}"
        assert mode == "generate", f"unexpected mode: {mode}"
        step = steps[min(idx, len(steps) - 1)]
        if step[0] == "submit":
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": SUBMIT_TOOL,
                        "args": submit_args(messages),
                        "id": f"call_{role}_{idx}",
                        "type": "tool_call",
                    }
                ],
            )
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

    return ScriptedChatModel(responder=responder)


BASELINE = BaselineSpec(
    name="econevals",
    workflow_key="econevals",
    team_layout=econevals_layout,
    run_case=run_econevals_case,
    build_replay_model=build_replay_model,
)
