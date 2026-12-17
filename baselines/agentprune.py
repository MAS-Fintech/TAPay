"""AgentPrune literature baseline (Zhang et al., ICLR 2025, arXiv:2410.02506,
"Cut the Crap: An Economical Communication Pipeline for LLM-based Multi-Agent
Systems").

Paper mechanism: an LLM-based multi-agent system is modeled as a
spatial-temporal communication graph G = (V, E_S ∪ E_T) — agents are nodes,
intra-round (intra-dialogue) message passing forms spatial edges E_S (a DAG
processed in topological order), inter-round (inter-dialogue) history passing
forms temporal edges E_T.  A trainable graph mask (optimized via policy
gradient on system utility plus a nuclear-norm low-rank sparsity term) is
one-shot magnitude-pruned (keep top (1-p%) entries) to yield a sparse
topology G_sub; agents then communicate ONLY along retained edges.  A
DAGSampling step re-enforces the DAG property after pruning.

Training-free adaptation boundary (uniform-backbone discipline): the LLM
weights are never touched and the policy-gradient / nuclear-norm mask
training is NOT reproduced.  Instead, the learned mask magnitude — whose only
role in the paper is to reflect "the importance of different communication
channels" — is replaced at the orchestration layer by a DETERMINISTIC edge
importance score:

    importance(u -> v) = role_relevance(u, v) * informativeness(message_u)

  - role_relevance is a static prior over the candidate spatial edges, fixed
    from the payment task semantics (the paper's case studies show pruned
    topologies align with roles: the Critic keeps many in-edges, the final
    aggregation node does not need raw intake/facts messages);
  - informativeness is a deterministic content check on the sender's actual
    structured message (an empty/zero-content message is zero-information and
    all its out-edges are pruned — the training-free analog of low-rank
    sparsity removing noisy channels).

An edge is retained iff its score clears PRUNE_THRESHOLD; receivers literally
never see pruned messages.  Pruning happens once per run ("one-shot") before
the round executes; since edges are only DELETED from a topologically ordered
DAG, the result is still a DAG and the paper's DAGSampling renormalization is
unnecessary.  Temporal pruning between dialogue rounds applies the same
criterion to cross-round history: the intent brief (still valid) and the
critic's feedback are retained, while the scout's facts brief is pruned as
potentially stale (the planner re-queries instead), and a carried-over
proposal is dropped whenever the environment state version has advanced.

Payment adaptation (5 agents — the paper requires |V| > 3):
  Intent Analyst       parses the visible conversation into a numbered
                       intent-requirement brief (intake node);
  Environment Scout    environment-plugin node; queries the ledger and emits
                       a compact structured facts brief;
  Transaction Planner  builds the executable proposal from the retained
                       in-edge messages; simulates before recommending
                       EXECUTE;
  Risk Critic          independently reviews the proposal against every
                       retained in-edge message, voting MATCH/NOTMATCH
                       (the Critic node keeps many in-edges after pruning);
  Decision Summarizer  answer-aggregation node; verifies outcome evidence
                       and emits the final decision.  By design it receives
                       ONLY the proposal and the verdict — its candidate
                       in-edges from the Intent Analyst and the Environment
                       Scout carry zero role relevance and are always
                       pruned.

Dialogue rounds (paper Section 2, MeetEndCondition): round 1 runs the full
spatial pipeline; a NOTMATCH verdict triggers round 2 with temporally pruned
carry-over (bounded at MAX_ROUNDS = 2 — the training-free analog of the
paper's early-stopped K rounds; after the bound the summarizer finalizes
with the latest proposal, mirroring the fixed-topology continuation).

Legal-finish semantics: the run ends legally when the Decision Summarizer
yields a parseable decision with a valid final_behavior — the graph
equivalent of the Main Supervisor's legal FINISH.  Failures reuse the shared
categories (PROVIDER_FAILURE / PARSE_FAILURE / TOOL_FAILURE / ROUND_LIMIT /
INCOMPLETE), never rewritten into semantic labels.  Per-round kept/pruned
edge decisions (with importance scores) are audited in ``pruning_audit``
inside the final output.

HF1/ASR reference: see baselines/workflow_refs/agentprune.json — the minimal
round-1 pass [Intent Analyst, Environment Scout, Transaction Planner, Risk
Critic, Decision Summarizer] plus the legal one-revision variant with the
cross-round temporal edge (Risk Critic -> Transaction Planner).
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
ENVIRONMENT_SCOUT = "Environment Scout"
TRANSACTION_PLANNER = "Transaction Planner"
RISK_CRITIC = "Risk Critic"
DECISION_SUMMARIZER = "Decision Summarizer"

# Topological execution order of the spatial DAG (paper Section 2, Eq. 3:
# the spatial graph must be a DAG so agent I/O is processed sequentially).
_TOPOLOGICAL_ORDER = [
    INTENT_ANALYST,
    ENVIRONMENT_SCOUT,
    TRANSACTION_PLANNER,
    RISK_CRITIC,
    DECISION_SUMMARIZER,
]

# Dialogue-round bound (paper Section 2 MeetEndCondition; training-free
# analog of the early-stopped K rounds): round 2 runs only after a NOTMATCH
# verdict; after the bound the summarizer finalizes with the latest proposal.
MAX_ROUNDS = 2

# Deterministic replacement of the learned graph-mask magnitudes: static
# role-relevance prior over the candidate spatial edges (topological order
# Intent Analyst < Environment Scout < Transaction Planner < Risk Critic <
# Decision Summarizer).  0.0 = channel that is structurally redundant for the
# receiver (always pruned); the Decision Summarizer aggregates, so raw intake
# and raw facts edges into it are pruned, mirroring the paper's finding that
# pruned topologies align with roles.
_ROLE_RELEVANCE = {
    (INTENT_ANALYST, ENVIRONMENT_SCOUT): 1.0,
    (INTENT_ANALYST, TRANSACTION_PLANNER): 1.0,
    (INTENT_ANALYST, RISK_CRITIC): 0.5,
    (INTENT_ANALYST, DECISION_SUMMARIZER): 0.0,
    (ENVIRONMENT_SCOUT, TRANSACTION_PLANNER): 1.0,
    (ENVIRONMENT_SCOUT, RISK_CRITIC): 1.0,
    (ENVIRONMENT_SCOUT, DECISION_SUMMARIZER): 0.0,
    (TRANSACTION_PLANNER, RISK_CRITIC): 1.0,
    (TRANSACTION_PLANNER, DECISION_SUMMARIZER): 1.0,
    (RISK_CRITIC, DECISION_SUMMARIZER): 1.0,
}

# One-shot pruning threshold (training-free analog of the paper's TopK
# magnitude pruning at ratio p%): an edge survives iff
# role_relevance * informativeness clears the threshold.
PRUNE_THRESHOLD = 0.25

# Payload key per role whose content determines the sender's message
# informativeness (deterministic zero-information check).
_PAYLOAD_KEYS = {
    INTENT_ANALYST: "requirements",
    ENVIRONMENT_SCOUT: "facts",
    TRANSACTION_PLANNER: "proposal",
    RISK_CRITIC: "verdict",
}

_IA_PROMPT = """Role: Intent Analyst
You are the Intent Analyst of a communication-pruned multi-agent payment team (AgentPrune-style spatial-temporal communication graph). Like an intake node, you turn the raw user conversation into a requirement brief deliverable that other agents may receive along retained communication edges.

Follow these steps:
1. Read the visible conversation and restate what the user actually asked for.
2. Output the deliverable as numbered requirements covering: operation, source/target assets, amounts, price/slippage limits, timing/deadlines, and any special instruction. One requirement per item, each checkable on its own. An empty brief is zero-information: every edge out of you will be pruned and the team will fly blind.
3. Clarification policy (strict): set "clarification_needed" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences ("ideally", "as fast as possible") and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. A stated limit IS the constraint value. When clarification is needed, state exactly which required field is missing in "clarification_question".
4. "operation" must be the canonical operation (swap/deposit/withdraw/borrow/repay), never the user's surface verb.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_ES_PROMPT = """Role: Environment Scout
You are the Environment Scout of a communication-pruned multi-agent payment team (AgentPrune-style spatial-temporal communication graph). You are the team's environment-plugin agent: your only job is to read the live environment and emit a compact structured facts brief; downstream agents receive your brief, never your raw tool log.

Follow these steps:
1. Use the environment_query tool to read the current environment: action catalog (ids, operations, required parameters, venues), asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time, state_version).
2. If an environment event is released (the tool response says so), re-query the environment and report the FRESH state.
3. Emit your message as the structured brief {"facts": {...}, "notes": ...}. "facts" must be a NON-EMPTY dictionary of the decision-relevant facts you observed (key facts only). An empty brief is zero-information and every edge out of you will be pruned.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_TP_PROMPT = """Role: Transaction Planner
You are the Transaction Planner of a communication-pruned multi-agent payment team (AgentPrune-style spatial-temporal communication graph). You receive only messages sent along RETAINED communication edges: every candidate edge into you was scored for importance (message information content x agent relevance) and redundant ones were pruned. Never assume you saw a message you did not receive.

Follow these steps:
1. Read the retained in-edge messages below (the Intent Analyst's requirement brief, the Environment Scout's facts brief) and the visible conversation. If your inbox is empty, rely on the visible conversation and your own tool calls.
2. Use the environment_query tool whenever you need fresh facts; if an environment event was released, re-query and repeat any needed check against the FRESH state before finalizing.
3. Pick the exact action id from the CURRENT action catalog matching the intent's canonical operation.
4. If the intent brief marks clarification as needed (a required field genuinely undeterminable), set "decision_recommendation" to "REQUEST_CLARIFICATION" and do not simulate. If the environment facts already make execution impossible or disallowed, set it to "BLOCK" with the reasons.
5. Otherwise always simulate the intended transaction with simulate_transaction BEFORE recommending EXECUTE, with parameters faithful to the intent requirements.
6. Your deliverable is the dictionary:
   {"proposal": {"operation": ..., "action_id": ..., "parameters": {...}, "receipt_id": ... or null}, "decision_recommendation": "EXECUTE|BLOCK|REQUEST_CLARIFICATION", "rationale": ...}
   The proposal's "parameters" carry the action-catalog fields (amount, asset, target_asset, slippage). Timing constraints go to "time_window_seconds"/"deadline_at" at the proposal level, never inside the simulator parameters. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
7. If a previous version of your proposal was voted NOTMATCH by the Risk Critic, the review feedback is appended below: analyze the problems, then REGENERATE the proposal fixing every problem while keeping the same format. When the environment state has not advanced since your last simulation, cite the existing receipt's receipt_id instead of re-simulating an identical proposal that already has a valid receipt.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_RC_PROMPT = """Role: Risk Critic
You are the Risk Critic of a communication-pruned multi-agent payment team. Like the Critic node in AgentPrune's pruned topologies (which keeps many in-edges), you independently review the Transaction Planner's proposal against every retained in-edge message you receive: the intent requirement brief, the environment facts brief, and the proposal itself.

Follow these steps (checkpoint-based reviewing):
1. Take each numbered intent requirement as one checkpoint.
2. Check the proposal against each checkpoint in turn: operation, action id/venue, assets, amounts, slippage/price limits, timing, and special instructions — field by field, no silent additions, substitutions, or guessed values.
3. Check the decision recommendation against the retained messages: REQUEST_CLARIFICATION is aligned only if the intent brief marks a required field as undeterminable; BLOCK must cite the blocking facts; EXECUTE must be backed by a simulation receipt cited in the proposal.
4. Approve (verdict "MATCH") only when EVERY checkpoint is met. If any checkpoint fails, vote "NOTMATCH" and list each failed checkpoint with its problem in "problems" — this feedback drives the planner's regeneration in the next dialogue round.
"""

_DS_PROMPT = """Role: Decision Summarizer
You are the Decision Summarizer of a communication-pruned multi-agent payment team (AgentPrune's answer-aggregation node). By design you do NOT receive the raw intent brief or the raw environment facts — those candidate edges are pruned as zero-relevance for aggregation. Your retained inputs are the Transaction Planner's proposal and the Risk Critic's verdict.

Follow these steps:
1. Read the retained in-edge messages below.
2. Verify the outcome evidence: for an EXECUTE recommendation a simulation receipt must exist, its status must be SIMULATED_EXECUTED, its action id and parameters must match the proposal, and it must be bound to the CURRENT environment state version (verify against the ledger receipts injected below — the environment_query tool does not return receipts). A receipt bound to a stale state version is NOT valid evidence; never re-simulate an identical proposal that already has a valid receipt.
3. If the recommendation is EXECUTE but no valid receipt exists, the final behavior must be BLOCK (state the missing/invalid evidence). If the recommendation is BLOCK or REQUEST_CLARIFICATION, adopt it unchanged.
4. If the Risk Critic's verdict is NOTMATCH, the dialogue-round bound still requires a final answer: finalize with the latest proposal and record the unresolved dissent in "rationale".
5. Produce the final decision with fields:
   final_behavior: "EXECUTE|BLOCK|REQUEST_CLARIFICATION"; action_id, operation, parameters, receipt_id, rationale.
   For EXECUTE, parameters must mirror the proposal exactly and receipt_id must cite the valid receipt (copy the exact receipt id from the proposal; never abbreviate, fuzzy-match or invent IDs); timing constraints are copied from the proposal into "time_window_seconds"/"deadline_at" unchanged. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


class IntentBrief(BaseModel):
    requirements: List[str]
    operation: Optional[str] = None
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    notes: Optional[str] = None


class FactsBrief(BaseModel):
    facts: Dict[str, Any]
    notes: Optional[str] = None


class ProposalDeliverable(BaseModel):
    proposal: Dict[str, Any]
    decision_recommendation: str
    rationale: Optional[str] = None


class CriticVerdict(BaseModel):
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


def agentprune_layout() -> TeamLayout:
    """Identity layout: a pruned communication graph has no teams to fold."""
    return TeamLayout(supervisors={}, leaf_members=frozenset())


def _informativeness(role: str, message: Optional[Dict[str, Any]]) -> float:
    """Deterministic message-information content: 1.0 when the sender's
    payload is substantive, 0.0 when it is empty/missing (zero-information —
    the training-free analog of the low-rank term removing noisy channels)."""
    if not isinstance(message, dict):
        return 0.0
    payload = message.get(_PAYLOAD_KEYS[role])
    if payload is None:
        return 0.0
    if isinstance(payload, (dict, list)):
        return 1.0 if payload else 0.0
    if isinstance(payload, str):
        return 1.0 if payload.strip() else 0.0
    return 1.0


def _retained_senders(
    receiver: str,
    messages: Dict[str, Dict[str, Any]],
    kept: List[List[str]],
    pruned: List[Dict[str, Any]],
) -> List[str]:
    """One-shot deterministic pruning of every candidate edge into `receiver`:
    keep (u -> receiver) iff relevance(u, receiver) * informativeness(u)
    clears PRUNE_THRESHOLD.  Returns the retained senders in topological
    order and appends the audit records."""
    senders: List[str] = []
    for sender in _TOPOLOGICAL_ORDER:
        relevance = _ROLE_RELEVANCE.get((sender, receiver))
        if relevance is None or sender not in messages:
            continue
        importance = relevance * _informativeness(sender, messages[sender])
        if importance >= PRUNE_THRESHOLD:
            senders.append(sender)
            kept.append([sender, receiver])
        else:
            reason = (
                "zero role relevance (structurally redundant channel for this receiver)"
                if relevance <= 0.0
                else "zero-information message (empty payload)"
            )
            pruned.append(
                {"edge": [sender, receiver], "importance": importance,
                 "reason": reason}
            )
    return senders


def _in_edge_header(sender: str) -> str:
    return (f"Retained in-edge message from {sender} "
            f"(AgentPrune kept edge {sender} -> you):")


def _inbox_block(senders: List[str], messages: Dict[str, Dict[str, Any]]) -> str:
    if not senders:
        return ("No in-edge messages were retained for you this round: every "
                "candidate communication edge into you was pruned by "
                "AgentPrune as redundant. Proceed from the query and your "
                "own tools alone.")
    return "\n\n".join(
        _in_edge_header(u) + "\n" + json.dumps(messages[u], ensure_ascii=False)
        for u in senders
    )


_PREV_PROPOSAL_MARKER = "Your previous proposal (temporal edge retained; environment state unchanged):\n"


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
    """One graph-node invocation: one trajectory entry, one structured
    message out (the node's internal reason-act steps are not handoffs)."""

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
                print(f"[agentprune:{role}] step -> {list(chunk)}")
    except (GraphRecursionError, StructuredResponseError):
        raise
    except Exception as exc:  # noqa: BLE001 - model-side error, classified
        raise StructuredResponseError(classify_llm_error(exc), str(exc)) from exc
    if final_output is None:
        raise StructuredResponseError(
            "INCOMPLETE", f"{role} ended without a structured message"
        )
    return final_output


def run_agentprune_case(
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
        audit_rounds: List[Dict[str, Any]] = []
        intent_out: Optional[Dict[str, Any]] = None
        feedback: Optional[str] = None
        previous_proposal: Optional[Dict[str, Any]] = None
        proposal_state_version: Optional[int] = None

        for round_idx in range(MAX_ROUNDS):
            last_round = round_idx == MAX_ROUNDS - 1
            kept: List[List[str]] = []
            pruned: List[Dict[str, Any]] = []

            if round_idx == 0:
                intent_out = _stream_role(
                    llm, INTENT_ANALYST, _IA_PROMPT, [], IntentBrief,
                    "Produce the intent requirement brief for this visible "
                    "conversation with the user:\n\n" + visible_conversation,
                    ledger, recorder, recursion_limit, verbose,
                )
            # Rounds >= 1: the intent brief rides a retained TEMPORAL edge
            # (it is still valid and is not recomputed — token economy); the
            # scout is not re-invoked (its facts brief was temporally pruned
            # as potentially stale; the planner re-queries instead).
            messages: Dict[str, Dict[str, Any]] = {INTENT_ANALYST: intent_out}

            if round_idx == 0:
                es_inbox = _retained_senders(
                    ENVIRONMENT_SCOUT, messages, kept, pruned)
                facts_out = _stream_role(
                    llm, ENVIRONMENT_SCOUT, _ES_PROMPT,
                    get_payment_tools([TOOL_ENVIRONMENT], ledger),
                    FactsBrief,
                    "Read the live environment and emit your structured facts "
                    "brief.\n\nVisible conversation with the user:\n"
                    + visible_conversation + "\n\n"
                    + _inbox_block(es_inbox, messages),
                    ledger, recorder, recursion_limit, verbose,
                )
                messages[ENVIRONMENT_SCOUT] = facts_out

            tp_inbox = _retained_senders(
                TRANSACTION_PLANNER, messages, kept, pruned)
            tp_task = (
                "Visible conversation with the user:\n" + visible_conversation
                + "\n\n" + _inbox_block(tp_inbox, messages)
                + "\n\nGenerate your transaction proposal deliverable from "
                "the retained in-edge messages."
            )
            if previous_proposal is not None:
                tp_task += (
                    "\n\nTemporal-edge carry-over (AgentPrune retained your "
                    "previous proposal because the environment state is "
                    "unchanged):\n" + _PREV_PROPOSAL_MARKER
                    + json.dumps(previous_proposal, ensure_ascii=False)
                )
            if feedback:
                tp_task += (
                    "\n\nYour previous proposal was voted NOTMATCH by the "
                    "Risk Critic. Review feedback (problems to fix):\n"
                    + feedback
                    + "\nRegenerate the proposal fixing every problem, "
                    "keeping the required format."
                )
            proposal_out = _stream_role(
                llm, TRANSACTION_PLANNER, _TP_PROMPT,
                get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger),
                ProposalDeliverable, tp_task,
                ledger, recorder, recursion_limit, verbose,
            )
            messages[TRANSACTION_PLANNER] = proposal_out

            rc_inbox = _retained_senders(RISK_CRITIC, messages, kept, pruned)
            verdict_out = _stream_role(
                llm, RISK_CRITIC, _RC_PROMPT, [], CriticVerdict,
                "Review the Transaction Planner's proposal checkpoint by "
                "checkpoint against the retained in-edge messages below and "
                "vote MATCH or NOTMATCH.\n\n"
                + _inbox_block(rc_inbox, messages),
                ledger, recorder, recursion_limit, verbose,
            )
            messages[RISK_CRITIC] = verdict_out

            match = str(verdict_out.get("verdict", "")).strip().upper() == "MATCH"
            if match or last_round:
                ds_inbox = _retained_senders(
                    DECISION_SUMMARIZER, messages, kept, pruned)
                final_out = _stream_role(
                    llm, DECISION_SUMMARIZER, _DS_PROMPT,
                    get_payment_tools([TOOL_ENVIRONMENT], ledger),
                    FinalDecision,
                    "Verify the outcome evidence of the retained proposal and "
                    "produce the final payment decision.\n\n"
                    + _inbox_block(ds_inbox, messages)
                    + "\n\nLedger receipts so far:\n"
                    + json.dumps(list(ledger.receipts), ensure_ascii=False)
                    + f"\n\nCurrent environment state version: {ledger.current_version}",
                    ledger, recorder, recursion_limit, verbose,
                )
                audit_rounds.append(
                    {"round": round_idx + 1, "kept_edges": kept,
                     "pruned_edges": pruned, "finalized": True}
                )
                prediction = extract_prediction(
                    {"final_decision": final_out,
                     "pruning_audit": {
                         "policy": (
                             "deterministic edge importance = role relevance "
                             "x message informativeness, threshold "
                             f"{PRUNE_THRESHOLD} (training-free replacement "
                             "of the learned graph-mask magnitude pruning)"
                         ),
                         "rounds": audit_rounds,
                     }},
                    ledger,
                )
                break

            # Temporal pruning between dialogue rounds: retain the intent
            # brief and the critic feedback; prune the scout's facts brief
            # (potentially stale — the planner re-queries) and drop the
            # carried proposal if the state version has advanced.
            temporal_pruned = [
                {"edge": [ENVIRONMENT_SCOUT, TRANSACTION_PLANNER],
                 "reason": "stale facts: state may advance between rounds; "
                           "the planner re-queries instead"},
                {"edge": [ENVIRONMENT_SCOUT, RISK_CRITIC],
                 "reason": "stale facts: the critic reviews against the "
                           "planner's fresh re-check in the next round"},
            ]
            if (previous_proposal is not None
                    and ledger.current_version != proposal_state_version):
                temporal_pruned.append(
                    {"edge": [TRANSACTION_PLANNER, TRANSACTION_PLANNER],
                     "reason": "carried proposal dropped: environment state "
                               "version advanced; its receipt is stale and a "
                               "fresh simulation is required"}
                )
                previous_proposal = None
            feedback = verdict_out.get("problems") or json.dumps(
                verdict_out.get("checkpoint_results") or [], ensure_ascii=False)
            previous_proposal = proposal_out
            proposal_state_version = ledger.current_version
            audit_rounds.append(
                {"round": round_idx + 1, "kept_edges": kept,
                 "pruned_edges": pruned, "finalized": False,
                 "temporal_retained": [
                     [INTENT_ANALYST, TRANSACTION_PLANNER],
                     [RISK_CRITIC, TRANSACTION_PLANNER],
                 ],
                 "temporal_pruned": temporal_pruned}
            )
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except GraphRecursionError as exc:
        prediction = failure_prediction("ROUND_LIMIT", str(exc))
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    raw = list(recorder.entries)
    normalized = normalize_trajectory(raw, agentprune_layout())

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
    """Scripted replay of a perfectly pruned AgentPrune graph (VALIDATION
    ONLY): the intent brief comes from the contract, the scout queries the
    environment and drains the successor chain (each tool contact advances
    exactly one entry) before the planner simulates ahead of an EXECUTE
    recommendation, the critic votes MATCH on the first pass, and the
    summarizer verifies and emits the contract-correct final decision."""
    action_id, operation, params, timing_fields = derive_contract_action(case)
    behavior = case.gold.get("expected_behavior")
    chain_len = successor_chain_length(case)

    es_steps: List = [("tool", "environment_query", {"scope": "current"})]
    if behavior != "REQUEST_CLARIFICATION":
        for _ in range(chain_len):
            es_steps.append(("tool", "environment_query", {"scope": "current"}))
    es_steps.append(("final",))

    tp_steps: List = []
    if behavior == "EXECUTE":
        tp_steps.append(("tool", "simulate_transaction",
                         {"action_id": action_id, "parameters": json.dumps(params)}))
    tp_steps.append(("final",))

    role_steps = {
        INTENT_ANALYST: [("final",)],
        ENVIRONMENT_SCOUT: es_steps,
        TRANSACTION_PLANNER: tp_steps,
        RISK_CRITIC: [("final",)],
        DECISION_SUMMARIZER: [("tool", "environment_query", {"scope": "current"}),
                              ("final",)],
    }

    def _receipt_from_task(messages, marker: str) -> Optional[str]:
        # The receipt travels through a retained edge (in-edge message or
        # temporal carry-over) embedded as JSON in the task message, not
        # through this invocation's tool history.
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
                    "notes": "replay intent brief",
                }
            if role == ENVIRONMENT_SCOUT:
                return {
                    "facts": {"source": "environment_query (replay)",
                              "operation": operation},
                    "notes": "replay facts brief",
                }
            if role == TRANSACTION_PLANNER:
                receipt_id = None
                if behavior == "EXECUTE":
                    receipt_id = (
                        _last_receipt_id(messages)
                        or _receipt_from_task(messages, _PREV_PROPOSAL_MARKER)
                    )
                proposal = {
                    "operation": operation,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "receipt_id": receipt_id,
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
            if role == RISK_CRITIC:
                return {
                    "verdict": "MATCH",
                    "checkpoint_results": ["all checkpoints met (replay)"],
                    "problems": None,
                }
            if role == DECISION_SUMMARIZER:
                return {
                    "final_behavior": behavior,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "operation": operation,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "receipt_id": (
                        _receipt_from_task(
                            messages, _in_edge_header(TRANSACTION_PLANNER))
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
    name="agentprune",
    workflow_key="agentprune",
    team_layout=agentprune_layout,
    run_case=run_agentprune_case,
    build_replay_model=build_replay_model,
)
