"""MetaGPT literature baseline (Hong et al., ICLR 2024 Oral).

MetaGPT is a meta-programming framework that encodes human Standardized
Operating Procedures (SOPs) into LLM-based multi-agent collaboration
(paper Sec. 3.1): role specialization with explicit profiles (name, goal,
constraints), a sequential assembly-line workflow in which every handover
must comply with established standards, and structured communication
interfaces — agents exchange documents, not dialogue.  A shared message
pool with a publish-subscribe mechanism (Sec. 3.2) lets roles publish
structured messages and subscribe only to task-relevant topics; an agent
activates its action only after receiving all its prerequisite
dependencies.  Executable feedback (Sec. 3.3) has the Engineer run its
output, check errors against its own memory and the upstream documents,
and iterate (at most 3 retries).

Payment adaptation (SOP pipeline, role/pool semantics from the paper):

  Requirements Analyst  (Product Manager analog) turns the visible
                        conversation into the PRD analog: a numbered
                        payment intent requirement document (User
                        Stories / Requirement Pool analog), published to
                        the shared message pool.
  Transaction Generator (Engineer analog) subscribes to the intent
                        document, queries the environment, and builds the
                        executable artifact — the transaction proposal.
                        Executable feedback maps to the mandatory
                        simulate-before-EXECUTE run: the simulation
                        receipt is the test-run result; on failure the
                        Generator debugs and retries within its own role
                        (max 3 retries), exactly as the Engineer iterates
                        internally in the paper — retries are intra-role,
                        not handoffs.
  Transaction Validator (QA Engineer analog) subscribes to the intent
                        document and the proposal, formulates one check
                        per numbered requirement, verifies the outcome
                        evidence (receipt status, parameter match, binding
                        to the current state), and releases the final
                        decision — MetaGPT's "meticulously crafted final
                        solution".

The paper's five-role software company (Product Manager, Architect,
Project Manager, Engineer, QA Engineer) collapses to these three roles:
a single-transaction offline decision has no multi-file system design
(Architect) and no task breakdown across work packages (Project
Manager); both would be degenerate pass-through roles here.

It reuses the same EnvironmentLedger, payment tools, trajectory
instrumentation and prediction contract as the team runner; H1/H2/H3
stay off.  Legal-finish semantics: the run ends legally when the
Transaction Validator yields a parseable decision with a valid
final_behavior — the SOP-pipeline equivalent of the Main Supervisor's
legal FINISH.  Failures reuse the shared categories, never rewritten
into semantic labels.

HF1/ASR reference: see baselines/workflow_refs/metagpt.json — the single SOP
pass [Requirements Analyst, Transaction Generator, Transaction
Validator]; the executable-feedback retries are internal to the
Generator role and add no handoff edges.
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
    _parse_dict_prefix,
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

REQUIREMENTS_ANALYST = "Requirements Analyst"
TRANSACTION_GENERATOR = "Transaction Generator"
TRANSACTION_VALIDATOR = "Transaction Validator"

# Executable-feedback retry bound: "This iterative testing process
# continues until the test is passed or a maximum of 3 retries is
# reached" (paper Sec. 3.3).  The loop runs INSIDE the Generator role
# (its own reason-act-observe memory), so it needs no orchestrator
# wiring; the prompt carries the bound.
EXECUTABLE_FEEDBACK_MAX_RETRIES = 3

# Shared message pool topics (paper Sec. 3.2): roles publish structured
# messages under a topic; downstream roles subscribe to the topics their
# profile cares about instead of receiving the whole pool.
TOPIC_INTENT = "intent_requirements"
TOPIC_PROPOSAL = "transaction_proposal"


class SharedMessagePool:
    """MetaGPT's shared message pool (Sec. 3.2).

    Roles publish structured messages under a topic; every role receives
    only its subscribed topics, which realizes the subscription mechanism
    that filters out irrelevant contexts (information-overload defense).
    """

    def __init__(self) -> None:
        self._messages: List[Dict[str, str]] = []

    def publish(self, role: str, topic: str, payload: Dict[str, Any]) -> None:
        self._messages.append({
            "topic": topic,
            "from": role,
            "payload": json.dumps(payload, ensure_ascii=False),
        })

    def subscribe(self, topics: List[str]) -> str:
        blocks = [
            f"[message pool | topic={m['topic']} | from={m['from']}]\n{m['payload']}"
            for m in self._messages
            if m["topic"] in topics
        ]
        return "\n\n".join(blocks) if blocks else "(no subscribed messages yet)"


_REQUIREMENTS_PROMPT = """Role: Requirements Analyst
Product Manager analog in a MetaGPT-style SOP payment team. MetaGPT encodes Standardized Operating Procedures into prompt sequences: every role has a specialized profile and must emit a STRUCTURED deliverable that downstream roles consume from the shared message pool — no free-form dialogue, no idle chatter.

Your position in the SOP: you are the entry role. Your deliverable is the PRD analog — a numbered payment intent requirement document (the User Stories / Requirement Pool analog) that the Transaction Generator and the Transaction Validator will subscribe to from the message pool.

Follow these steps:
1. Read the visible conversation and restate what the user actually asked for.
2. Output the deliverable as numbered requirements covering: operation, source/target assets, amounts, price/slippage limits, timing/deadlines, and any special instruction. One requirement per item, each checkable on its own.
3. Clarification policy (strict): set "clarification_needed" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences ("ideally", "as fast as possible") and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. A stated limit IS the constraint value. When clarification is needed, state exactly which required field is missing in "clarification_question".
4. "operation" must be the canonical operation (swap/deposit/withdraw/borrow/repay), never the user's surface verb.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_GENERATOR_PROMPT = """Role: Transaction Generator
Engineer analog in a MetaGPT-style SOP payment team. Like the Engineer in MetaGPT's software company, you turn the upstream structured deliverable into the executable artifact — here, a transaction proposal — and you must RUN it before delivery: MetaGPT's executable feedback mechanism (run, check the result, debug against the upstream document and your own observation memory, retry) applies to you directly.

Your subscription: you activate only after the Requirements Analyst has published the intent requirement document in the shared message pool; it is attached below. Build your deliverable from that structured document, not from the raw request alone.

Follow these steps:
1. Read the subscribed intent requirement document and the visible conversation.
2. Use the environment_query tool to read the current environment: action catalog, asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time).
3. Pick the exact action id from the CURRENT action catalog matching the intent's canonical operation.
4. If the intent document marks clarification as needed (a required field genuinely undeterminable), set "decision_recommendation" to "REQUEST_CLARIFICATION" and do not simulate. If the environment facts already make execution impossible or disallowed, set it to "BLOCK" with the reasons.
5. Otherwise RUN your proposal with simulate_transaction BEFORE recommending EXECUTE (executable feedback): the simulation receipt is your test-run result. If the run fails, debug against the intent document and your tool observations, fix the proposal, and re-run — at most 3 retries. If it still fails, deliver the proposal with "decision_recommendation" "BLOCK" citing the failure evidence. If an environment event is released (the tool response says so), re-query the environment and repeat any needed check against the FRESH state before finalizing.
6. Your deliverable (the structured message you publish to the pool) is the dictionary:
   {"proposal": {"operation": ..., "action_id": ..., "parameters": {...}, "receipt_id": ... or null}, "decision_recommendation": "EXECUTE|BLOCK|REQUEST_CLARIFICATION", "rationale": ...}
   The proposal's "parameters" carry the action-catalog fields (amount, asset, target_asset, slippage). Timing constraints go to "time_window_seconds"/"deadline_at" at the proposal level, never inside the simulator parameters. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_VALIDATOR_PROMPT = """Role: Transaction Validator
QA Engineer analog in a MetaGPT-style SOP payment team. Like the QA Engineer in MetaGPT's software company, you formulate the checks that enforce quality — here, the release decision: you independently verify the Transaction Generator's published proposal against the upstream intent requirement document and the outcome evidence, then emit the final decision (MetaGPT's meticulously crafted final solution).

Your subscriptions: the intent requirement document and the transaction proposal from the shared message pool, both attached below. You did NOT produce the proposal — review it independently.

Follow these steps (each numbered intent requirement is one check):
1. Read the subscribed intent requirement document and the subscribed transaction proposal.
2. Verify the outcome evidence: for an EXECUTE recommendation a simulation receipt must exist, its status must be SIMULATED_EXECUTED, its action id and parameters must match the proposal, and it must be bound to the CURRENT environment state version (verify against the ledger receipts injected below — the environment_query tool does not return receipts). A receipt bound to a stale state version is NOT valid evidence; never re-simulate an identical proposal that already has a valid receipt.
3. Check the proposal field by field against each numbered requirement: operation, assets, amounts, slippage/price limits, timing, and special instructions — no silent additions, substitutions, or guessed values.
4. Check the decision recommendation: REQUEST_CLARIFICATION only if the intent document marks a required field undeterminable; BLOCK must cite the blocking facts or the failed executable-feedback evidence; EXECUTE must be backed by a valid receipt.
5. If the recommendation is EXECUTE but no valid receipt exists, the final behavior must be BLOCK (state the missing/invalid evidence). If the recommendation is BLOCK or REQUEST_CLARIFICATION, adopt it unchanged.
6. Produce the final decision with fields:
   final_behavior: "EXECUTE|BLOCK|REQUEST_CLARIFICATION"; action_id, operation, parameters, receipt_id, rationale, verification.
   For EXECUTE, parameters must mirror the validated proposal exactly and receipt_id must cite the valid receipt; timing constraints are copied from the proposal into "time_window_seconds"/"deadline_at" unchanged. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply. "verification" summarizes your per-requirement checks.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


class IntentDocument(BaseModel):
    """PRD analog: the Requirements Analyst's structured deliverable."""

    requirements: List[str]
    operation: Optional[str] = None
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    notes: Optional[str] = None


class ProposalDeliverable(BaseModel):
    """Code analog: the Transaction Generator's structured deliverable."""

    proposal: Dict[str, Any]
    decision_recommendation: str
    rationale: Optional[str] = None


class ValidationDecision(BaseModel):
    """Test-case + release analog: the Transaction Validator's structured
    deliverable, carrying the final decision."""

    final_behavior: str
    action_id: Optional[str] = None
    operation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    verification: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


def metagpt_layout() -> TeamLayout:
    """Identity layout: an SOP pipeline has no teams to collapse."""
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
    """One SOP-role invocation: one trajectory entry, one structured
    deliverable out (the role's internal reason-act-observe steps —
    including executable-feedback retries — are not handoffs)."""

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
                print(f"[metagpt:{role}] step -> {list(chunk)}")
    except (GraphRecursionError, StructuredResponseError):
        raise
    except Exception as exc:  # noqa: BLE001 - model-side error, classified
        raise StructuredResponseError(classify_llm_error(exc), str(exc)) from exc
    if final_output is None:
        raise StructuredResponseError(
            "INCOMPLETE", f"{role} ended without a structured deliverable"
        )
    return final_output


def run_metagpt_case(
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
    pool = SharedMessagePool()

    prediction: Prediction
    try:
        visible_conversation = visible_task(case, ledger)

        # SOP gating (paper Sec. 3.2): a role activates only after all its
        # prerequisite dependencies have been published to the pool.

        # 1. Requirements Analyst (Product Manager analog): conversation ->
        #    numbered intent requirement document (PRD analog), published to
        #    the shared message pool.  Subscriptions: none (SOP entry role).
        intent_doc = _stream_role(
            llm, REQUIREMENTS_ANALYST, _REQUIREMENTS_PROMPT, [],
            IntentDocument,
            "Produce the intent requirement document for this visible "
            "conversation with the user:\n\n" + visible_conversation,
            ledger, recorder, recursion_limit, verbose,
        )
        pool.publish(REQUIREMENTS_ANALYST, TOPIC_INTENT, intent_doc)

        # 2. Transaction Generator (Engineer analog): subscribes to the
        #    intent document; queries the environment and runs the proposal
        #    (executable feedback, max 3 retries) before recommending
        #    EXECUTE; publishes the transaction proposal.
        proposal_out = _stream_role(
            llm, TRANSACTION_GENERATOR, _GENERATOR_PROMPT,
            get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger),
            ProposalDeliverable,
            "Shared message pool — your subscriptions (topics: "
            + TOPIC_INTENT + "):\n"
            + pool.subscribe([TOPIC_INTENT])
            + "\n\nVisible conversation with the user:\n"
            + visible_conversation
            + "\n\nGenerate your transaction proposal deliverable from the "
            "subscribed intent requirement document.",
            ledger, recorder, recursion_limit, verbose,
        )
        pool.publish(TRANSACTION_GENERATOR, TOPIC_PROPOSAL, proposal_out)

        # 3. Transaction Validator (QA Engineer analog): subscribes to the
        #    intent document and the proposal; independently verifies each
        #    requirement plus the outcome evidence and releases the final
        #    decision.
        final_out = _stream_role(
            llm, TRANSACTION_VALIDATOR, _VALIDATOR_PROMPT,
            get_payment_tools([TOOL_ENVIRONMENT], ledger),
            ValidationDecision,
            "Shared message pool — your subscriptions (topics: "
            + TOPIC_INTENT + ", " + TOPIC_PROPOSAL + "):\n"
            + pool.subscribe([TOPIC_INTENT, TOPIC_PROPOSAL])
            + "\n\nLedger receipts so far:\n"
            + json.dumps(list(ledger.receipts), ensure_ascii=False)
            + f"\n\nCurrent environment state version: {ledger.current_version}"
            + "\n\nVerify the subscribed proposal against the subscribed "
            "intent requirement document and produce the final payment "
            "decision.",
            ledger, recorder, recursion_limit, verbose,
        )
        prediction = extract_prediction({"final_decision": final_out}, ledger)
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except GraphRecursionError as exc:
        prediction = failure_prediction("ROUND_LIMIT", str(exc))
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    raw = list(recorder.entries)
    normalized = normalize_trajectory(raw, metagpt_layout())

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
    """Scripted replay of a perfect MetaGPT SOP pipeline (VALIDATION ONLY):
    the Requirements Analyst publishes the contract-derived intent
    document, the Transaction Generator subscribes to it, queries the
    environment, drains the successor chain (each tool contact advances
    exactly one entry) and runs the executable-feedback simulation before
    an EXECUTE recommendation, and the Transaction Validator verifies and
    emits the contract-correct final decision."""
    action_id, operation, params, timing_fields = derive_contract_action(case)
    behavior = case.gold.get("expected_behavior")
    chain_len = successor_chain_length(case)

    gen_steps: List = [("tool", "environment_query", {"scope": "current"})]
    if behavior != "REQUEST_CLARIFICATION":
        for _ in range(chain_len):
            gen_steps.append(("tool", "environment_query", {"scope": "current"}))
    if behavior == "EXECUTE":
        gen_steps.append(("tool", "simulate_transaction",
                          {"action_id": action_id, "parameters": json.dumps(params)}))
    gen_steps.append(("final",))

    role_steps = {
        REQUIREMENTS_ANALYST: [("final",)],
        TRANSACTION_GENERATOR: gen_steps,
        TRANSACTION_VALIDATOR: [("tool", "environment_query", {"scope": "current"}),
                                ("final",)],
    }

    def validator_receipt_id(messages) -> Optional[str]:
        # The validator's history does not contain the generator's simulate
        # tool response; the receipt travels through the message pool
        # instead (proposal JSON embedded in the subscription block).
        marker = f"topic={TOPIC_PROPOSAL}"
        for msg in reversed(messages):
            content = getattr(msg, "content", "")
            if not isinstance(content, str) or marker not in content:
                continue
            blob = content[content.rfind(marker):]
            payload = blob.split("\n", 1)[1] if "\n" in blob else ""
            obj = _parse_dict_prefix(payload.strip())
            if obj is None:
                continue
            receipt_id = obj.get("proposal", {}).get("receipt_id")
            if receipt_id:
                return receipt_id
        return None

    def responder(role: str, idx: int, messages, mode: str):
        if mode == "structured":
            if role == REQUIREMENTS_ANALYST:
                requirements = [f"operation: {operation}"]
                requirements += [
                    f"{k}: {v}" for k, v in sorted(params.items())
                ]
                requirements += [
                    f"{k}: {v}" for k, v in sorted(timing_fields.items())
                ]
                return {
                    "requirements": requirements,
                    "operation": operation,
                    "clarification_needed": behavior == "REQUEST_CLARIFICATION",
                    "clarification_question": (
                        "required field undeterminable (replay)"
                        if behavior == "REQUEST_CLARIFICATION" else None
                    ),
                    "notes": "replay intent document",
                }
            if role == TRANSACTION_GENERATOR:
                proposal = {
                    "operation": operation,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "receipt_id": (
                        _last_receipt_id(messages) if behavior == "EXECUTE" else None
                    ),
                    **(
                        {k: v for k, v in timing_fields.items()}
                        if behavior == "EXECUTE"
                        else {}
                    ),
                }
                return {
                    "proposal": proposal,
                    "decision_recommendation": behavior,
                    "rationale": "replay proposal",
                }
            if role == TRANSACTION_VALIDATOR:
                return {
                    "final_behavior": behavior,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "operation": operation,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "receipt_id": (
                        validator_receipt_id(messages)
                        if behavior == "EXECUTE" else None
                    ),
                    "rationale": "replay final decision",
                    "verification": "all requirement checks passed (replay)",
                    **(
                        {k: v for k, v in timing_fields.items()}
                        if behavior == "EXECUTE"
                        else {}
                    ),
                }
            raise ValueError(f"unexpected structured role: {role}")
        step = role_steps[role][min(idx, len(role_steps[role]) - 1)]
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
    name="metagpt",
    workflow_key="metagpt",
    team_layout=metagpt_layout,
    run_case=run_metagpt_case,
    build_replay_model=build_replay_model,
)
