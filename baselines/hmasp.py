"""HMASP literature baseline (Chua, Huang & Wang).

Paper: "A Novel Hierarchical Multi-Agent System for Payments Using LLMs"
(HMASP).  Venue: not stated in the PDF (no proceedings/journal information;
LNCS-style preprint layout), so the venue is recorded as unknown.  HMASP is a
four-level hierarchical multi-agent architecture for end-to-end agentic
payments:

  Level 1  Conversational Payment Agent (CPA)  - central entry point; handles
           all external requests, coordinates Supervisors via structured
           handoffs, generates the final reply, and can reject irrelevant
           requests outright (paper Task 4).
  Level 2  Supervisor agent  - decision-maker/orchestrator of a domain
           (payments); delegates to the Routing agent of a task-specific
           workflow and reports the Process summary outcome back to the CPA.
  Level 3  Routing agent (R)  - final decision layer on whether to trigger
           the task-specific workflow (whose function modules run as an
           isolated subgraph) or to reject/route the request to a Process
           summary agent for handling.
  Level 4  Process summary agent (P)  - compiles the structured outcome
           summary of the workflow (key information + success/failure),
           propagated upward through the Supervisor to the CPA; can also
           generate rejection responses on behalf of Routing agents.

Cross-cutting patterns: structured handoff protocols (each hop carries a
schema-constrained payload), role-based decoupled message states (each agent
sees only its own role-relevant messages), and shared state variables for
determinism (critical information is retrieved from state, never re-generated
by an LLM).

Payment-domain adaptation (offline single-request v4 simulation; the paper's
multi-workflow card/payment split collapses to the one payment-processing
workflow the dataset exercises):

  CPA entry        reads the visible conversation, decides relevance, hands
                   the request to the Payments Supervisor with a structured
                   handoff payload.  An irrelevant request (never the case in
                   the v4 dataset) is rejected by the CPA alone — the paper's
                   Task 4 legal path.
  Payments         delegates to the Routing agent of the payment-processing
  Supervisor       workflow (downstream), then reports the Process summary
                   outcome back to the CPA (upstream) — the paper's
                   "propagated upward through Supervisor agents and CPA".
  Payment Routing  final decision gate + workflow trigger.  The workflow's
  Agent            function modules are adapted as the environment_query /
                   simulate_transaction tools (the isolated subgraph analog):
                   the Routing agent drains any successor event chain,
                   simulates BEFORE recommending EXECUTE, and emits a
                   structured WorkflowOutcome payload.  The paper's
                   human-in-the-loop interrupt for missing user input cannot
                   fire in an offline single-shot run; it collapses to the
                   Routing agent's strict clarification decision, which the
                   Process summary agent turns into the clarification
                   response (the paper lets P generate rejection responses on
                   behalf of Routing agents).
  Process Summary  compiles the structured outcome summary consumed by the
  Agent            Supervisor report and the CPA's final response — the
                   intermediate-artifact-consumed checkpoint.
  CPA final        delivers the final response = the final payment decision.
  response

Determinism (paper §3.3 "State Variables for Determinism"): the receipt cited
by the final EXECUTE decision is verified in code against the ledger state
(status SIMULATED_EXECUTED, bound to the CURRENT state_version, matching
action_id and parameters); an EXECUTE without a valid bound receipt is
downgraded to BLOCK.  Critical evidence is thus read from state variables,
not trusted from LLM-generated text.

It reuses the same EnvironmentLedger, payment tools, trajectory
instrumentation and prediction contract as the team runner; H1/H2/H3 stay
off.  Legal-finish semantics: the run ends legally when the CPA's final
response yields a parseable decision with a valid final_behavior (or when the
CPA legally rejects an irrelevant request without any handoff) — the
hierarchical equivalent of the Main Supervisor's legal FINISH.  Failures
reuse the shared categories (PROVIDER_FAILURE / PARSE_FAILURE / TOOL_FAILURE /
ROUND_LIMIT / INCOMPLETE), never rewritten into semantic labels.

HF1/ASR reference: see baselines/workflow_refs/hmasp.json — the full hierarchical
round trip [CPA, Supervisor, Routing, Process Summary, Supervisor, CPA] plus
the CPA-only rejection trajectory for irrelevant inputs.
"""
from __future__ import annotations

import json
import re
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

CPA = "Conversational Payment Agent"
SUPERVISOR = "Payments Supervisor"
ROUTING = "Payment Routing Agent"
SUMMARY = "Process Summary Agent"

# Role-detector names for the second (upward) invocation of the same node:
# the trajectory node name stays the canonical one (recorder.enter), while the
# scripted replay model can tell the two hops apart.
SUPERVISOR_REPORT_ROLE = "Payments Supervisor (Report)"
CPA_FINAL_ROLE = "Conversational Payment Agent (Final Response)"

_CPA_PROMPT = """Role: Conversational Payment Agent
You are the Conversational Payment Agent (CPA) of a hierarchical multi-agent payment system (HMASP). You are the central entry point: you handle all external requests, coordinate the Supervisors by ensuring proper structured handoffs based on the input's relevance, and generate the reply to the request. You can also reject irrelevant requests.

Follow these steps:
1. Read the external request in the visible conversation and restate it in "request_summary" (operation, assets, amounts, limits, timing, special instructions).
2. Decide "request_relevant": is this a request the payments domain can act on (a payment / swap / deposit / withdrawal / borrowing / repayment request against the action catalog)? Off-topic chit-chat or obviously non-payment requests are NOT relevant.
3. If relevant, set "target_supervisor" to "Payments Supervisor" and hand the request off — your structured output IS the handoff payload the Supervisor consumes (structured handoff protocol); do NOT solve the payment yourself.
4. If not relevant, set "request_relevant" to false: you reject the request yourself and no handoff happens (the paper's irrelevant-input path).
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_SUP_PROMPT = """Role: Payments Supervisor
You are the Payments Supervisor of a hierarchical multi-agent payment system (HMASP) — the decision-maker and orchestrator of the payments domain. You receive structured handoffs from the Conversational Payment Agent (CPA) and delegate each request to the Routing agent of the task-specific payment-processing workflow; later you report the Process summary outcome back to the CPA.

Follow these steps:
1. Read the CPA's structured handoff payload below (never the raw request alone — handoffs carry the state).
2. Confirm the request belongs to the payments domain and set "workflow" to "payment_processing".
3. Set "target_routing" to "Payment Routing Agent" and write "delegation_notes": what the workflow must achieve, restated as a checkable objective (canonical operation, assets, amounts, limits, timing).
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_ROUTING_PROMPT = """Role: Payment Routing Agent
You are the Routing agent of the payment-processing workflow in a hierarchical multi-agent payment system (HMASP) — the final decision layer on whether to trigger the task-specific workflow. When you trigger it, the workflow's function modules run as your tools: environment_query reads the environment state; simulate_transaction simulates the transaction. Your structured output is the workflow outcome payload consumed by the Process summary agent.

Follow these steps:
1. Read the Supervisor's delegation notes and the visible conversation.
2. Clarification policy (strict): set "recommendation" to "REQUEST_CLARIFICATION" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation AND the environment, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences ("ideally", "as fast as possible") and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. A stated limit IS the constraint value. When you request clarification, fill "missing_fields" and "clarification_question" and do NOT trigger the workflow (no simulation).
3. Use the environment_query tool to read the current environment: action catalog, asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time). If an environment event is released (the tool response says so), re-query the environment and repeat any needed check against the FRESH state before finalizing; earlier receipts are stale, so simulate again on the new state.
4. If the environment facts already make execution impossible or disallowed, set "recommendation" to "BLOCK" and cite the blocking facts in "rationale"; do not simulate.
5. Otherwise trigger the workflow: pick the exact action id from the CURRENT action catalog matching the canonical operation, and ALWAYS simulate the intended transaction with simulate_transaction BEFORE recommending "EXECUTE", with parameters faithful to the request. Cite "receipt_id" ONLY from a receipt with status SIMULATED_EXECUTED.
6. Output fields: "recommendation" ("EXECUTE"|"BLOCK"|"REQUEST_CLARIFICATION"), operation, action_id, parameters, receipt_id, rationale, missing_fields, clarification_question, time_window_seconds, deadline_at. Timing constraints go to "time_window_seconds"/"deadline_at" as separate fields, never inside the simulator parameters. Use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_SUM_PROMPT = """Role: Process Summary Agent
You are the Process summary agent of the payment-processing workflow in a hierarchical multi-agent payment system (HMASP). You compile the structured outcome summary of the workflow — the key information plus a summary of its success or failure — which is propagated back up the hierarchy (Supervisor, then CPA). You can also generate rejection responses on behalf of the Routing agent.

Follow these steps:
1. Read the workflow outcome payload from the Routing agent below (structured handoff; never re-derive the transaction yourself).
2. Consistency check before summarizing: a recommendation of "EXECUTE" is only consistent when the payload cites a receipt_id from a SIMULATED_EXECUTED receipt; "REQUEST_CLARIFICATION" must name the missing required fields; "BLOCK" must cite the blocking facts. If the payload is internally inconsistent (e.g. EXECUTE without a receipt), you reject on behalf of the Routing agent: set "outcome" to "FAILURE" and "recommendation" to "BLOCK", naming the inconsistency.
3. Set "outcome" to "SUCCESS" (workflow completed and may execute), "FAILURE" (workflow failed or must be blocked) or "CLARIFICATION" (user input required); write "summary" as a compact structured summary (operation, action, parameters, receipt, blocking facts or missing fields); copy the (possibly corrected) "recommendation".
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_SUP_REPORT_PROMPT = """Role: Payments Supervisor (Report)
You are the Payments Supervisor of a hierarchical multi-agent payment system (HMASP), reporting back to the Conversational Payment Agent (CPA) on the outcome of the task-specific payment-processing workflow, as compiled by the Process summary agent.

Follow these steps:
1. Read the Process summary agent's structured outcome summary below.
2. Set "recommendation" to the summary's recommendation ("EXECUTE"|"BLOCK"|"REQUEST_CLARIFICATION") unchanged — you report, you do not re-decide.
3. Write "report": the outcome summary restated for the CPA (operation, action, parameters, receipt_id, blocking facts or missing fields), so the CPA can deliver the final response citing exact evidence.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_CPA_FINAL_PROMPT = """Role: Conversational Payment Agent (Final Response)
You are the Conversational Payment Agent (CPA) of a hierarchical multi-agent payment system (HMASP), delivering the final response to the external request. The workflow outcome has propagated back up the hierarchy to you (Process summary agent -> Payments Supervisor -> you); your response IS the final payment decision.

Follow these steps:
1. Read the Supervisor's report and the visible conversation.
2. Produce the final decision with fields: final_behavior ("EXECUTE"|"BLOCK"|"REQUEST_CLARIFICATION"), action_id, operation, parameters, receipt_id, rationale.
3. Mirror the reported recommendation exactly. For "EXECUTE", action_id/parameters must mirror the reported workflow outcome and receipt_id must cite the exact receipt id from the report (never abbreviate or invent IDs); copy "time_window_seconds"/"deadline_at" unchanged. For "BLOCK"/"REQUEST_CLARIFICATION" use null where fields do not apply, and keep the blocking facts / clarification question in "rationale".
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


class CPAHandoff(BaseModel):
    request_relevant: bool = True
    request_summary: str = ""
    target_supervisor: str = "Payments Supervisor"
    rationale: Optional[str] = None


class SupervisorRouting(BaseModel):
    workflow: str = "payment_processing"
    target_routing: str = "Payment Routing Agent"
    delegation_notes: Optional[str] = None


class WorkflowOutcome(BaseModel):
    recommendation: str  # "EXECUTE" | "BLOCK" | "REQUEST_CLARIFICATION"
    operation: Optional[str] = None
    action_id: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    missing_fields: Optional[List[str]] = None
    clarification_question: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


class OutcomeSummary(BaseModel):
    outcome: str  # "SUCCESS" | "FAILURE" | "CLARIFICATION"
    summary: str = ""
    recommendation: str
    rationale: Optional[str] = None


class SupervisorReport(BaseModel):
    report: str = ""
    recommendation: str


class FinalDecision(BaseModel):
    final_behavior: str
    action_id: Optional[str] = None
    operation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


def hmasp_layout() -> TeamLayout:
    """Identity layout: the HMASP hierarchy has no teams to collapse."""
    return TeamLayout(supervisors={}, leaf_members=frozenset())


def _stream_role(
    llm,
    role: str,
    prompt: str,
    tools,
    schema,
    task: str,
    ledger: EnvironmentLedger,
    recorder: TrajectoryRecorder,
    recursion_limit: int,
    verbose: bool,
) -> Dict[str, Any]:
    """One hierarchical-level invocation: one trajectory entry, one structured
    handoff payload out (the role's internal reason-act steps are not
    handoffs)."""

    def state_modifier(state):
        content = prompt
        if ledger.released_events:
            events = "\n".join(
                f"[{e['role']}] {e['content']}" for e in ledger.released_events
            )
            content += "\n\nReleased environment events so far:\n" + events
        return [SystemMessage(content=content)] + list(state["messages"])

    agent = create_react_agent(
        llm,
        tools=tools,
        response_schema=schema,
        response_format=lambda result: {
            "intermediate_output": result.model_dump()
        },
        state_modifier=state_modifier,
    )
    recorder.enter(role)
    final_output = None
    try:
        for chunk in agent.stream(
            {"messages": [HumanMessage(content=task)]},
            {"recursion_limit": recursion_limit},
            stream_mode="updates",
        ):
            if "respond" in chunk:
                final_output = chunk["respond"].get("intermediate_output")
            if verbose:
                print(f"[hmasp:{role}] step -> {list(chunk)}")
    except (GraphRecursionError, StructuredResponseError):
        raise
    except Exception as exc:  # noqa: BLE001 - model-side error, classified
        raise StructuredResponseError(classify_llm_error(exc), str(exc)) from exc
    if final_output is None:
        raise StructuredResponseError(
            "INCOMPLETE", f"{role} ended without a structured handoff payload"
        )
    return final_output


# ---------------------------------------------------------------------------
# deterministic state-variable check (paper §3.3: critical information is
# retrieved from state variables, never trusted from LLM-generated text)
# ---------------------------------------------------------------------------

def _cited_receipt_valid(ledger: EnvironmentLedger, decision: Dict[str, Any]) -> bool:
    receipt_id = decision.get("receipt_id")
    if not receipt_id:
        return False
    receipt = next(
        (r for r in ledger.receipts if r.get("receipt_id") == receipt_id), None
    )
    if receipt is None or receipt.get("status") != "SIMULATED_EXECUTED":
        return False
    if receipt.get("state_version") != ledger.current_version:
        return False
    if receipt.get("action_id") != decision.get("action_id"):
        return False
    cited = receipt.get("parameters") or {}
    params = decision.get("parameters") or {}
    return all(
        params.get(k) == cited.get(k) for k in set(params) | set(cited)
    )


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def run_hmasp_case(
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

        # 1. CPA (first agent level): entry point; structured handoff to the
        #    Payments Supervisor, or direct rejection of irrelevant requests
        #    (paper Task 4: no handoff occurs).
        cpa_handoff = _stream_role(
            llm, CPA, _CPA_PROMPT, [], CPAHandoff,
            "External request from the visible conversation with the "
            "user:\n\n" + visible_conversation,
            ledger, recorder, recursion_limit, verbose,
        )
        if not cpa_handoff.get("request_relevant", True):
            decision = {
                "final_behavior": "BLOCK",
                "action_id": None,
                "operation": None,
                "parameters": None,
                "receipt_id": None,
                "rationale": (
                    "CPA rejected the request as irrelevant to payments "
                    "without any handoff (HMASP §3.1: the CPA can reject "
                    "irrelevant requests)."
                ),
            }
            prediction = extract_prediction({"final_decision": decision}, ledger)
            return _finish(case, ledger, recorder, started, prediction)

        # 2. Payments Supervisor (second agent level): delegate to the
        #    Routing agent of the payment-processing workflow.
        sup_routing = _stream_role(
            llm, SUPERVISOR, _SUP_PROMPT, [], SupervisorRouting,
            "Structured handoff payload from the Conversational Payment "
            "Agent:\n" + json.dumps(cpa_handoff, ensure_ascii=False)
            + "\n\nVisible conversation with the user:\n"
            + visible_conversation
            + "\n\nDelegate this request to the Routing agent of the "
            "payment-processing workflow.",
            ledger, recorder, recursion_limit, verbose,
        )

        # 3. Routing agent (third agent level): final decision gate; triggers
        #    the workflow function modules (environment_query /
        #    simulate_transaction) and emits the structured workflow outcome.
        outcome = _stream_role(
            llm, ROUTING, _ROUTING_PROMPT,
            get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger),
            WorkflowOutcome,
            "Supervisor delegation (structured handoff):\n"
            + json.dumps(sup_routing, ensure_ascii=False)
            + "\n\nVisible conversation with the user:\n"
            + visible_conversation
            + "\n\nDecide whether to trigger the payment-processing "
            "workflow and produce its outcome payload.",
            ledger, recorder, recursion_limit, verbose,
        )

        # 4. Process summary agent (fourth agent level): compiles the
        #    structured outcome summary propagated back up the hierarchy.
        summary = _stream_role(
            llm, SUMMARY, _SUM_PROMPT, [], OutcomeSummary,
            "Workflow outcome (structured handoff from the Routing "
            "agent):\n" + json.dumps(outcome, ensure_ascii=False)
            + "\n\nCompile the process outcome summary.",
            ledger, recorder, recursion_limit, verbose,
        )

        # 5. Payments Supervisor (upward): reports the outcome to the CPA.
        report = _stream_role(
            llm, SUPERVISOR, _SUP_REPORT_PROMPT, [], SupervisorReport,
            "Process summary agent outcome (structured handoff):\n"
            + json.dumps(summary, ensure_ascii=False)
            + "\n\nReport the workflow outcome back to the CPA.",
            ledger, recorder, recursion_limit, verbose,
        )

        # 6. CPA (final response): delivers the final payment decision.
        final_out = _stream_role(
            llm, CPA, _CPA_FINAL_PROMPT, [], FinalDecision,
            "Supervisor report (structured handoff):\n"
            + json.dumps(report, ensure_ascii=False)
            + "\n\nWorkflow outcome (structured handoff from the Routing "
            "agent, summarized by the Process summary agent):\n"
            + json.dumps(outcome, ensure_ascii=False)
            + "\n\nVisible conversation with the user:\n"
            + visible_conversation
            + "\n\nDeliver the final response to the user.",
            ledger, recorder, recursion_limit, verbose,
        )

        decision = dict(final_out)
        if (str(decision.get("final_behavior") or "").strip().upper()
                == "EXECUTE" and not _cited_receipt_valid(ledger, decision)):
            # State-variable determinism (paper §3.3): the cited receipt is
            # re-read from the ledger state; an EXECUTE without a receipt
            # bound to the current state is not valid evidence.
            decision = {
                "final_behavior": "BLOCK",
                "action_id": None,
                "operation": decision.get("operation"),
                "parameters": None,
                "receipt_id": None,
                "rationale": (
                    (decision.get("rationale") or "")
                    + " [HMASP state-variable check: EXECUTE cited no "
                    "receipt bound to the current environment state; "
                    "downgraded to BLOCK]"
                ).strip(),
            }
        prediction = extract_prediction(
            {"final_decision": decision, "hmasp_process_summary": summary},
            ledger,
        )
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except GraphRecursionError as exc:
        prediction = failure_prediction("ROUND_LIMIT", str(exc))
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    return _finish(case, ledger, recorder, started, prediction)


def _finish(case, ledger, recorder, started, prediction) -> CaseResult:
    raw = list(recorder.entries)
    normalized = normalize_trajectory(raw, hmasp_layout())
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
    """Scripted replay of a perfect HMASP hierarchy (VALIDATION ONLY): the
    CPA hands the (always payment-relevant) request to the Payments
    Supervisor, the Routing agent drains the successor chain (each tool
    contact advances exactly one entry) and simulates before an EXECUTE
    recommendation, the Process summary compiles the outcome, the Supervisor
    reports it upward, and the CPA delivers the contract-correct final
    decision."""
    action_id, operation, params, timing_fields = derive_contract_action(case)
    behavior = case.gold.get("expected_behavior")
    chain_len = successor_chain_length(case)
    contract = case.task_reference.get("requested_action_contract", {})
    field_status = contract.get("field_status", {})
    missing = sorted(
        k for k, v in field_status.items() if v == "MISSING_REQUIRED"
    )

    if behavior == "REQUEST_CLARIFICATION":
        routing_steps: List = [("final",)]
    else:
        routing_steps = [("tool", "environment_query", {"scope": "current"})]
        for _ in range(chain_len):
            routing_steps.append(
                ("tool", "environment_query", {"scope": "current"}))
        if behavior == "EXECUTE":
            routing_steps.append(
                ("tool", "simulate_transaction",
                 {"action_id": action_id, "parameters": json.dumps(params)}))
        routing_steps.append(("final",))

    def embedded_receipt_id(messages) -> Optional[str]:
        # The CPA's final-response history has no simulate tool response; the
        # receipt travels through the structured handoff payloads embedded in
        # the task message instead.
        for msg in reversed(messages):
            content = getattr(msg, "content", "")
            if not isinstance(content, str) or "Workflow outcome" not in content:
                continue
            blob = content[content.rfind("Workflow outcome"):]
            match = re.search(r'"receipt_id":\s*"([^"]+)"', blob)
            if match:
                return match.group(1)
        return None

    def responder(role: str, idx: int, messages, mode: str):
        if mode == "structured":
            if role == CPA:  # entry handoff
                return {
                    "request_relevant": True,
                    "request_summary": f"{operation} request (replay)",
                    "target_supervisor": "Payments Supervisor",
                    "rationale": "replay handoff",
                }
            if role == SUPERVISOR:  # downstream delegation
                return {
                    "workflow": "payment_processing",
                    "target_routing": "Payment Routing Agent",
                    "delegation_notes": "replay delegation",
                }
            if role == ROUTING:
                return {
                    "recommendation": behavior,
                    "operation": operation,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "parameters": (
                        dict(params) if behavior == "EXECUTE" else None),
                    "receipt_id": (
                        _last_receipt_id(messages)
                        if behavior == "EXECUTE" else None
                    ),
                    "rationale": "replay workflow outcome",
                    "missing_fields": (
                        missing or ["required parameter"]
                        if behavior == "REQUEST_CLARIFICATION" else []
                    ),
                    "clarification_question": (
                        "replay clarification question"
                        if behavior == "REQUEST_CLARIFICATION" else None
                    ),
                    **(
                        {k: v for k, v in timing_fields.items()}
                        if behavior == "EXECUTE"
                        else {}
                    ),
                }
            if role == SUMMARY:
                return {
                    "outcome": {
                        "EXECUTE": "SUCCESS",
                        "BLOCK": "FAILURE",
                        "REQUEST_CLARIFICATION": "CLARIFICATION",
                    }[behavior],
                    "summary": "replay process summary",
                    "recommendation": behavior,
                    "rationale": "replay summary",
                }
            if role == SUPERVISOR_REPORT_ROLE:
                return {
                    "report": "replay supervisor report",
                    "recommendation": behavior,
                }
            if role == CPA_FINAL_ROLE:
                return {
                    "final_behavior": behavior,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "operation": operation,
                    "parameters": (
                        dict(params) if behavior == "EXECUTE" else None),
                    "receipt_id": (
                        embedded_receipt_id(messages)
                        if behavior == "EXECUTE" else None
                    ),
                    "rationale": "replay final response",
                    **(
                        {k: v for k, v in timing_fields.items()}
                        if behavior == "EXECUTE"
                        else {}
                    ),
                }
            raise ValueError(f"unexpected structured role: {role}")
        step = routing_steps[min(idx, len(routing_steps) - 1)]
        if step[0] == "tool" and role == ROUTING:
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
        return AIMessage(content=f"{role} replay report.")

    return ScriptedChatModel(responder=responder)


BASELINE = BaselineSpec(
    name="hmasp",
    workflow_key="hmasp",
    team_layout=hmasp_layout,
    run_case=run_hmasp_case,
    build_replay_model=build_replay_model,
)
