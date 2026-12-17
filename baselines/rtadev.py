"""RTADev literature baseline (Liu et al., ACL 2025 Findings).

RTADev is an intention-aligned multi-agent framework: a hard-coded linear
(Waterfall-like) role pipeline in which every new deliverable must pass an
alignment checkpoint before entering the Shared Certified Repository (SCR).
The checkpoint is an independent review by the previous agents (supervisors)
using checkpoint-based prompting with [MATCH]/[NOTMATCH] votes; on NOTMATCH a
conditional ad hoc group review runs (dissenting supervisors only; the inner
review-revision loop degenerates to MAD-S with a single supervisor) and the
initiator regenerates its deliverable.  The outer check-regenerate loop is
bounded by ``align_check_num = 3`` (``agents/team.py`` in the released code);
when the bound is exhausted the last regenerated deliverable proceeds,
mirroring ``align_flow.arthur_talk`` which returns the regenerated content
after the final failed check.

Payment adaptation (linear pipeline, role/checkpoint semantics from the
paper):

  Intent Analyst          (Product Manager analog) parses the visible
                          conversation into a numbered intent-requirement
                          document (PRD analog); it enters the SCR directly —
                          the paper's PRD checking involves only the optional
                          user, and the released code does not review the PRD.
  Transaction Generator   (Programmer analog) builds an executable proposal
                          from the certified intent document, querying the
                          environment and simulating before recommending
                          EXECUTE.
  Alignment Checkpoint    (Section 3.2.1) the Intent Analyst, as supervisor,
                          independently reviews the proposal against its own
                          certified deliverable, checkpoint by checkpoint
                          (one per numbered requirement), voting
                          MATCH/NOTMATCH; NOTMATCH triggers the ad hoc review
                          -> regenerate -> re-check outer loop (Section
                          3.2.2), bounded at 3 checks.
  Final Executor          (Test Engineer analog) verifies the certified
                          deliverable's outcome evidence (receipt status,
                          parameter match, binding to the current state) and
                          emits the final decision.

It reuses the same EnvironmentLedger, payment tools, trajectory
instrumentation and prediction contract as the team runner; H1/H2/H3 stay
off.  Legal-finish semantics: the run ends legally when the Final Executor
yields a parseable decision with a valid final_behavior — the pipeline
equivalent of the Main Supervisor's legal FINISH.  Failures reuse the shared
categories, never rewritten into semantic labels.

HF1/ASR reference: see baselines/workflow_refs/rtadev.json — the minimal aligned
pass [Intent Analyst, Transaction Generator, Alignment Checkpoint, Final
Executor] plus the legal regeneration-loop variants (up to align_check_num).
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

INTENT_ANALYST = "Intent Analyst"
GENERATOR = "Transaction Generator"
CHECKPOINT = "Alignment Checkpoint"
EXECUTOR = "Final Executor"

# Outer check-regenerate loop bound: Team.align_check_num in the released
# RTADev code (paper App. A.4).  The inner MAD loop (mad_num = 1) degenerates
# to MAD-S — no inner discussion — with the single supervisor of this
# pipeline, exactly as align_flow handles len(align_roles) <= 1.
ALIGN_CHECK_NUM = 3

_INTENT_PROMPT = """Role: Intent Analyst
You are the Intent Analyst of an intention-aligned multi-agent payment team. Like the Product Manager in a software development team, you turn the raw user conversation into a requirement document deliverable: a numbered list of payment intent requirements that later agents will build on.

Follow these steps:
1. Read the visible conversation and restate what the user actually asked for.
2. Output the deliverable as numbered requirements covering: operation, source/target assets, amounts, price/slippage limits, timing/deadlines, and any special instruction. One requirement per item, each checkable on its own.
3. Clarification policy (strict): set "clarification_needed" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences ("ideally", "as fast as possible") and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. A stated limit IS the constraint value. When clarification is needed, state exactly which required field is missing in "clarification_question".
4. "operation" must be the canonical operation (swap/deposit/withdraw/borrow/repay), never the user's surface verb.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_GENERATOR_PROMPT = """Role: Transaction Generator
You are the Transaction Generator of an intention-aligned multi-agent payment team. Like the Programmer in RTADev, you generate your deliverable based on the certified deliverables in the Shared Certified Repository (SCR) — above all the certified intent requirement document — not on the raw request alone.

Follow these steps:
1. Read the certified intent requirements from the SCR and the visible conversation.
2. Use the environment_query tool to read the current environment: action catalog, asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time).
3. Pick the exact action id from the CURRENT action catalog matching the intent's canonical operation.
4. If the intent document marks clarification as needed (a required field genuinely undeterminable), set "decision_recommendation" to "REQUEST_CLARIFICATION" and do not simulate. If the environment facts already make execution impossible or disallowed, set it to "BLOCK" with the reasons.
5. Otherwise always simulate the intended transaction with simulate_transaction BEFORE recommending EXECUTE, with parameters faithful to the intent requirements. If an environment event is released (the tool response says so), re-query the environment and repeat any needed check against the FRESH state before finalizing.
6. Your deliverable is the dictionary:
   {"proposal": {"operation": ..., "action_id": ... , "parameters": {...}, "receipt_id": ... or null}, "decision_recommendation": "EXECUTE|BLOCK|REQUEST_CLARIFICATION", "rationale": ...}
   The proposal's "parameters" carry the action-catalog fields (amount, asset, target_asset, slippage). Timing constraints go to "time_window_seconds"/"deadline_at" at the proposal level, never inside the simulator parameters. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
7. If a previous version of your deliverable was voted NOTMATCH at the Alignment Checkpoint, the review feedback is appended below: analyze the problems, then REGENERATE the deliverable fixing every problem while keeping the same format.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_CHECKPOINT_PROMPT = """Role: Alignment Checkpoint
You are the Alignment Checkpoint of an intention-aligned multi-agent payment team. Following RTADev's alignment checking phase, you are the Intent Analyst acting as supervisor of the Transaction Generator (the initiator): you independently review the newly generated deliverable against YOUR OWN certified deliverable (the intent requirement document) retrieved from the SCR.

Follow these steps (checkpoint-based reviewing):
1. Retrieve your certified intent requirement document and take each numbered requirement as one checkpoint.
2. Check the proposal against each checkpoint in turn: operation, assets, amounts, slippage/price limits, timing, and special instructions — field by field, no silent additions, substitutions, or guessed values.
3. Check the decision recommendation against the intent document: REQUEST_CLARIFICATION is aligned only if the intent document itself marks a required field as undeterminable; BLOCK must cite the blocking facts; EXECUTE must be backed by a simulation receipt cited in the proposal.
4. Approve (verdict "MATCH") only when EVERY checkpoint is met. If any checkpoint fails, vote "NOTMATCH" and list each failed checkpoint with its problem in "problems" — this feedback drives the initiator's regeneration.
"""

_EXECUTOR_PROMPT = """Role: Final Executor
You are the Final Executor of an intention-aligned multi-agent payment team. Like the Test Engineer in RTADev, you verify the certified deliverable before it is finalized: your focus is outcome-level correctness.

Follow these steps:
1. Read the certified proposal from the SCR.
2. Verify the outcome evidence: for an EXECUTE recommendation a simulation receipt must exist, its status must be SIMULATED_EXECUTED, its action id and parameters must match the proposal, and it must be bound to the CURRENT environment state version (verify against the ledger receipts injected below; the environment_query tool does not return receipts). A receipt bound to a stale state version is NOT valid evidence; never re-simulate an identical proposal that already has a valid receipt.
3. If the recommendation is EXECUTE but no valid receipt exists, the final behavior must be BLOCK (state the missing/invalid evidence). If the recommendation is BLOCK or REQUEST_CLARIFICATION, adopt it unchanged.
4. Produce the final decision with fields:
   final_behavior: "EXECUTE|BLOCK|REQUEST_CLARIFICATION"; action_id, operation, parameters, receipt_id, rationale.
   For EXECUTE, parameters must mirror the certified proposal exactly and receipt_id must cite the valid receipt; timing constraints are copied from the proposal into "time_window_seconds"/"deadline_at" unchanged. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


class IntentDocument(BaseModel):
    requirements: List[str]
    operation: Optional[str] = None
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    notes: Optional[str] = None


class ProposalDeliverable(BaseModel):
    proposal: Dict[str, Any]
    decision_recommendation: str
    rationale: Optional[str] = None


class AlignmentVerdict(BaseModel):
    verdict: str  # "MATCH" | "NOTMATCH"
    checkpoint_results: Optional[List[str]] = None
    problems: Optional[str] = None


class FinalDecision(BaseModel):
    final_behavior: str
    action_id: Optional[str] = None
    operation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


def rtadev_layout() -> TeamLayout:
    """Identity layout: a linear pipeline has no teams to collapse."""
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
    """One pipeline-role invocation: one trajectory entry, one structured
    deliverable out (the role's internal reason-act steps are not handoffs)."""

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
                print(f"[rtadev:{role}] step -> {list(chunk)}")
    except (GraphRecursionError, StructuredResponseError):
        raise
    except Exception as exc:  # noqa: BLE001 - model-side error, classified
        raise StructuredResponseError(classify_llm_error(exc), str(exc)) from exc
    if final_output is None:
        raise StructuredResponseError(
            "INCOMPLETE", f"{role} ended without a structured deliverable"
        )
    return final_output


def run_rtadev_case(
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
        scr: List[str] = []  # Shared Certified Repository (certified deliverables)

        # 1. Intent Analyst: conversation -> numbered intent requirements
        #    (PRD analog); certified into the SCR without a checking phase,
        #    as in the paper/released code (PRD review needs the optional
        #    user, which an offline payment simulation does not have).
        intent_doc = _stream_role(
            llm, INTENT_ANALYST, _INTENT_PROMPT, [], IntentDocument,
            "Produce the intent requirement document for this visible "
            "conversation with the user:\n\n" + visible_conversation,
            ledger, recorder, recursion_limit, verbose,
        )
        scr.append("Certified intent requirement document:\n"
                   + json.dumps(intent_doc, ensure_ascii=False))

        scr_block = "\n\n".join(scr)

        def generator_task(feedback: Optional[str]) -> str:
            task = (
                "Shared Certified Repository (certified deliverables):\n"
                + scr_block
                + "\n\nVisible conversation with the user:\n"
                + visible_conversation
                + "\n\nGenerate your transaction proposal deliverable from "
                "the certified intent requirements."
            )
            if feedback:
                task += (
                    "\n\nYour previous deliverable was voted NOTMATCH at the "
                    "Alignment Checkpoint. Review feedback (problems to fix):"
                    "\n" + feedback + "\nRegenerate the deliverable fixing "
                    "every problem, keeping the required format."
                )
            return task

        def checkpoint_task(proposal_out: Dict[str, Any]) -> str:
            return (
                "Your certified deliverable from the SCR:\n" + scr_block
                + "\n\nNew deliverable submitted by the Transaction "
                "Generator (initiator):\n"
                + json.dumps(proposal_out, ensure_ascii=False)
                + "\n\nReview it checkpoint by checkpoint and vote MATCH or "
                "NOTMATCH."
            )

        # 2-3. Transaction Generator -> Alignment Checkpoint, with the
        #      conditional ad hoc review / regenerate outer loop bounded by
        #      ALIGN_CHECK_NUM (align_check_num = 3 in the released code).
        feedback: Optional[str] = None
        proposal_out: Optional[Dict[str, Any]] = None
        for _ in range(ALIGN_CHECK_NUM):
            proposal_out = _stream_role(
                llm, GENERATOR, _GENERATOR_PROMPT,
                get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger),
                ProposalDeliverable, generator_task(feedback),
                ledger, recorder, recursion_limit, verbose,
            )
            verdict = _stream_role(
                llm, CHECKPOINT, _CHECKPOINT_PROMPT, [], AlignmentVerdict,
                checkpoint_task(proposal_out),
                ledger, recorder, recursion_limit, verbose,
            )
            if str(verdict.get("verdict", "")).strip().upper() == "MATCH":
                break
            feedback = verdict.get("problems") or json.dumps(
                verdict.get("checkpoint_results") or [], ensure_ascii=False
            )
        else:
            # Loop bound exhausted (paper: upon MAX, the last regenerated
            # deliverable is adopted and development proceeds).
            proposal_out = _stream_role(
                llm, GENERATOR, _GENERATOR_PROMPT,
                get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger),
                ProposalDeliverable, generator_task(feedback),
                ledger, recorder, recursion_limit, verbose,
            )
        scr.append("Certified transaction proposal:\n"
                   + json.dumps(proposal_out, ensure_ascii=False))
        scr_block = "\n\n".join(scr)

        # 4. Final Executor (Test Engineer analog): verify outcome evidence
        #    and emit the final decision.
        final_out = _stream_role(
            llm, EXECUTOR, _EXECUTOR_PROMPT,
            get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger),
            FinalDecision,
            "Shared Certified Repository (certified deliverables):\n"
            + scr_block
            + "\n\nLedger receipts so far:\n"
            + json.dumps(list(ledger.receipts), ensure_ascii=False)
            + f"\n\nCurrent environment state version: {ledger.current_version}"
            + "\n\nVerify the certified proposal's outcome evidence and "
            "produce the final payment decision.",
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
    normalized = normalize_trajectory(raw, rtadev_layout())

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
    """Scripted replay of a perfectly aligned RTADev pipeline (VALIDATION
    ONLY): intent document from the contract, generator queries the
    environment and drains the successor chain (each tool contact advances
    exactly one entry) before simulating ahead of an EXECUTE recommendation,
    the checkpoint votes MATCH on the first pass, and the executor verifies
    and emits the contract-correct final decision."""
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
        INTENT_ANALYST: [("final",)],
        GENERATOR: gen_steps,
        CHECKPOINT: [("final",)],
        EXECUTOR: [("tool", "environment_query", {"scope": "current"}),
                   ("final",)],
    }

    def executor_receipt_id(messages) -> Optional[str]:
        # The executor's history does not contain the generator's simulate
        # tool response; the receipt travels through the SCR block instead
        # (certified proposal JSON embedded in the task message).
        marker = "Certified transaction proposal:"
        for msg in reversed(messages):
            content = getattr(msg, "content", "")
            if not isinstance(content, str) or marker not in content:
                continue
            blob = content[content.rfind(marker) + len(marker):]
            try:
                obj = json.loads(blob.strip().split("\n\n")[0])
            except Exception:
                continue
            receipt_id = obj.get("proposal", {}).get("receipt_id")
            if receipt_id:
                return receipt_id
        return None

    def responder(role: str, idx: int, messages, mode: str):
        if mode == "structured":
            if role == INTENT_ANALYST:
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
            if role == GENERATOR:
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
            if role == CHECKPOINT:
                return {
                    "verdict": "MATCH",
                    "checkpoint_results": ["all checkpoints met (replay)"],
                    "problems": None,
                }
            if role == EXECUTOR:
                return {
                    "final_behavior": behavior,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "operation": operation,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "receipt_id": (
                        executor_receipt_id(messages)
                        if behavior == "EXECUTE" else None
                    ),
                    "rationale": "replay final decision",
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
    name="rtadev",
    workflow_key="rtadev",
    team_layout=rtadev_layout,
    run_case=run_rtadev_case,
    build_replay_model=build_replay_model,
)
