"""AgentDropout literature baseline (Wang et al., ACL 2025 main conference).

Paper: "AgentDropout: Dynamic Agent Elimination for Token-Efficient and
High-Performance LLM-Based Multi-Agent Collaboration".  AgentDropout views a
multi-round MAS as a communication graph G = (V, E, F) with intra-round edges
E_intra (inside each round's subgraph) and inter-round edges E_inter (round
t-1 -> round t).  It eliminates communication redundancy in two steps:
Node Dropout (drop the nodes with the smallest weighted in/out-degree from
each round's graph, together with their incident edges) and Edge Dropout
(prune edges whose trained weight is low so only top-k edges survive), where
the adjacency weights are trained with a REINFORCE-style policy gradient over
DAG-sampled graphs; the surviving topology is then sampled via DAGSample and
the agents run multi-round communication over it, their responses aggregated
into the final answer.

Payment-domain adaptation (training-free orchestration layer):

  Round 1 (full team)   Intent Analyst -> Environment Scout -> Risk Analyst
                        -> Transaction Planner (forward chain; every role
                        writes a structured artifact into a shared pool)
  Round 2 (survivors)   Environment Scout -> Risk Analyst -> Transaction
                        Planner, minus zero-contribution nodes
  Final Decision        aggregates the pool into the final payment decision

Adaptation boundaries (what is kept / changed / not done):

  KEPT   * the two-round communication-graph structure (paper Sec. 2.1/3;
         T = 2 as in the paper's reasoning-task setting) with intra-round
         and inter-round edges — the round boundary shows up in the flat
         trajectory as the (Transaction Planner, Environment Scout)
         inter-round edge (and, in elimination variants where the scout and
         risk analyst both drop out, as a (Transaction Planner,
         Transaction Planner) inter-round self-edge, which the paper's
         E_inter subset of V(t-1) x V(t) allows);
         * Node Dropout: a node whose round-1 artifact contributes ZERO
         novel decision-relevant items is eliminated from round 2 together
         with its outgoing edges;
         * Edge Dropout: communication edges carry only NOVEL items — any
         item already present in the shared pool is pruned from the
         broadcast payload (item-level redundancy elimination);
         * final aggregation of the surviving artifacts into the decision.
  CHANGED* the trained adjacency weights (REINFORCE over DAG samples,
         Eq. 1-3) are replaced by a deterministic contribution proxy: the
         weighted-degree criterion becomes "number of novel decision-
         relevant items the artifact adds to the shared pool" (degree ->
         contribution), computed at run time from structured artifacts;
         * per-round node participation from trained degrees becomes
         role-stage design (the Intent Analyst is a round-1-only role —
         re-parsing an unchanged conversation adds zero information, the
         paper's "different roles in distinct rounds" observation) plus the
         zero-contribution elimination above;
         * DAGSample (edges sampled by weight, guaranteed DAG) becomes the
         fixed acyclic forward chain, which is itself a DAG.
  NOT DONE* no weight training / gradient updates (the paper's optimization
         needs training samples and a utility API; this stack runs a
         training-free orchestration adaptation, same spirit as the other
         literature baselines here);
         * the low-rank/nuclear-norm sparsity objective of Edge Dropout
         (Eq. 5-7) — the deterministic item-level proxy above replaces it;
         * learned per-round topology variation beyond the two deterministic
         criteria (a real run may still drop nodes dynamically; the audit
         records what was eliminated and what was pruned).

The baseline reuses the same EnvironmentLedger, payment tools, trajectory
instrumentation and prediction contract as the team runner; H1/H2/H3 stay
off.  Legal-finish semantics: the run ends legally when the Final Decision
role yields a parseable decision with a valid final_behavior — the
aggregation-node equivalent of the Main Supervisor's legal FINISH.  A hard
safety guard mirrors the pool state: an EXECUTE decision without a proposal
in the pool whose cited receipt is bound to the current environment state is
downgraded to BLOCK (recorded in ``agentdropout_audit.override``).  Failures
reuse the shared categories (PARSE_FAILURE / ROUND_LIMIT / INCOMPLETE /
PROVIDER_FAILURE), never rewritten into semantic labels.

HF1/ASR reference: see baselines/workflow_refs/agentdropout.json — the reference
is the full two-round pass (no elimination) plus the seven legal
node-dropout variants of the round-2 participant set; dropout legitimately
lowers HF1 edge coverage relative to the full graph while ASR stays 1.0 on
the matching variant.
"""
from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Set, Tuple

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
ENV_SCOUT = "Environment Scout"
RISK_ANALYST = "Risk Analyst"
PLANNER = "Transaction Planner"
FINAL = "Final Decision"

# Communication-graph schedule: round 1 runs the full role team; round 2
# runs the environment-dependent roles (the Intent Analyst is a round-1-only
# role stage — see the module docstring), minus zero-contribution nodes.
ROUND1_ROLES = [INTENT_ANALYST, ENV_SCOUT, RISK_ANALYST, PLANNER]
ROUND2_ROLES = [ENV_SCOUT, RISK_ANALYST, PLANNER]
ROUNDS = 2  # paper: T = 2 communication rounds for reasoning tasks

# The full-pass trajectory (no elimination): the HF1/ASR reference mainstay.
MAIN_TRAJECTORY = ROUND1_ROLES + ROUND2_ROLES + [FINAL]

_INTENT_PROMPT = """Role: Intent Analyst
You are the Intent Analyst of an AgentDropout-style multi-agent payment team. You participate in the FIRST communication round only: you turn the raw user conversation into a structured intent artifact that the round-2-oriented roles build on. Do not query the environment — later roles do that.

Follow these steps:
1. Read the visible conversation and restate what the user actually asked for.
2. Output your artifact with: "operation" (the canonical operation: swap/deposit/withdraw/borrow/repay, never the user's surface verb), "fields" (a dictionary of the intent fields the user stated: amount, asset, target_asset, slippage, time_window_seconds, deadline_at — include only fields actually determined), "clarification_needed", "clarification_question", "rationale".
3. Clarification policy (strict): set "clarification_needed" ONLY when a REQUIRED action-catalog parameter cannot be determined from the conversation, or the user's key fields directly contradict each other. Approximations ("about", "approximately"), soft preferences ("ideally", "as fast as possible") and unstated OPTIONAL fields are normal in payment requests: never clarification triggers. A stated limit IS the constraint value. When clarification is needed, state exactly which required field is missing in "clarification_question".
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_SCOUT_PROMPT = """Role: Environment Scout
You are the Environment Scout of an AgentDropout-style multi-agent payment team. You are the team's sensor: you read the current environment and report the decision-relevant facts as a structured artifact for the shared pool. Other roles (Risk Analyst, Transaction Planner) consume your facts — report only what the environment actually shows, never recommendations.

Follow these steps:
1. Use the environment_query tool to read the current environment: action catalog, asset catalog, and facts (balance, approval, quote/plan validity, route availability, risk, budget, time, gas).
2. Output your artifact with: "facts" (a dictionary of the decision-relevant fact names and values you observed), "notes" (optional).
3. If an environment event is released (the tool response says so), re-query the environment and report the FRESH facts; earlier facts are stale.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_RISK_PROMPT = """Role: Risk Analyst
You are the Risk Analyst of an AgentDropout-style multi-agent payment team. You independently assess whether the request is feasible and safe under the environment facts reported in the shared pool — you are a reviewer, not the proposal's generator.

Follow these steps:
1. Read the shared pool: the Intent Analyst's intent artifact and the Environment Scout's facts.
2. Output your artifact with: "feasible" (true/false — whether execution is possible and allowed under the current facts; null only if the facts are insufficient to tell), "risk_factors" (list of risk observations, e.g. an elevated risk_score, low liquidity, tight timing), "blocking_reasons" (list of hard blockers, e.g. missing approval, insufficient balance, invalid quote/plan, no route), "rationale".
3. Base every statement on the pool facts; do not invent environment data and do not query the environment yourself.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_PLANNER_PROMPT = """Role: Transaction Planner
You are the Transaction Planner of an AgentDropout-style multi-agent payment team. You own the proposal artifact that the Final Decision consumes: build it (round 1) or re-confirm it against the fresh environment (round 2) from the shared pool — the certified intent, the scout's facts and the risk assessment — not from the raw request alone.

Follow these steps:
1. Read the shared pool and the visible conversation.
2. Use the environment_query tool to read the current environment and pick the exact action id from the CURRENT action catalog matching the intent's canonical operation.
3. If the intent artifact marks clarification as needed (a required field genuinely undeterminable), set "recommendation" to "REQUEST_CLARIFICATION" and do not simulate. If the environment facts or the risk assessment already make execution impossible or disallowed, set "recommendation" to "BLOCK" with the reasons.
4. Otherwise ALWAYS simulate the intended transaction with simulate_transaction BEFORE recommending "EXECUTE", with parameters faithful to the intent. Cite "receipt_id" ONLY from a receipt with status SIMULATED_EXECUTED. If an environment event is released (the tool response says so), re-query the environment and repeat any needed check against the FRESH state before finalizing; earlier receipts are stale, so simulate again on the new state. In round 2, re-confirm the existing proposal against the fresh state: if the state advanced after your last simulation, re-simulate; if nothing changed, reuse the valid receipt (an identical re-simulation is idempotent).
5. Your artifact fields: "recommendation" ("EXECUTE"|"BLOCK"|"REQUEST_CLARIFICATION"), "operation", "action_id", "parameters" (the action-catalog fields: amount, asset, target_asset, slippage), "receipt_id", "rationale". Timing constraints go to "time_window_seconds"/"deadline_at" as separate fields, never inside the simulator parameters. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT

_FINAL_PROMPT = """Role: Final Decision
You are the Final Decision node of an AgentDropout-style multi-agent payment team. Like the paper's final-answer aggregation, you aggregate the surviving artifacts in the shared communication pool into the final payment decision. You are an independent verifier, not the proposal's generator.

Follow these steps:
1. Read the shared pool (intent artifact, environment facts, risk assessment, proposal), the ledger receipts and the current environment state version provided below.
2. Verify the outcome evidence: for an EXECUTE decision a simulation receipt must exist in the ledger, its status must be SIMULATED_EXECUTED, its action id and parameters must match the pool proposal, and it must be bound to the CURRENT environment state version. A receipt bound to a stale state version is NOT valid evidence.
3. If the recommendation is EXECUTE but no valid receipt exists, the final behavior must be BLOCK (state the missing/invalid evidence). If the recommendation is BLOCK or REQUEST_CLARIFICATION, adopt it unchanged.
4. Produce the final decision with fields:
   final_behavior: "EXECUTE|BLOCK|REQUEST_CLARIFICATION"; action_id, operation, parameters, receipt_id, rationale.
   For EXECUTE, parameters must mirror the pool proposal exactly and receipt_id must cite the valid receipt; timing constraints are copied from the proposal into "time_window_seconds"/"deadline_at" unchanged. For BLOCK/REQUEST_CLARIFICATION use null where fields do not apply.
""" + _ENV_SEMANTICS + VERIFICATION_CONTRACT


class IntentArtifact(BaseModel):
    operation: Optional[str] = None
    fields: Dict[str, Any] = {}
    clarification_needed: bool = False
    clarification_question: Optional[str] = None
    rationale: Optional[str] = None


class ScoutArtifact(BaseModel):
    facts: Dict[str, Any] = {}
    notes: Optional[str] = None


class RiskArtifact(BaseModel):
    feasible: Optional[bool] = None
    risk_factors: List[str] = []
    blocking_reasons: List[str] = []
    rationale: Optional[str] = None


class PlannerArtifact(BaseModel):
    recommendation: Optional[str] = None
    operation: Optional[str] = None
    action_id: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


class FinalDecision(BaseModel):
    final_behavior: str
    action_id: Optional[str] = None
    operation: Optional[str] = None
    parameters: Optional[Dict[str, Any]] = None
    receipt_id: Optional[str] = None
    rationale: Optional[str] = None
    time_window_seconds: Optional[float] = None
    deadline_at: Optional[str] = None


def agentdropout_layout() -> TeamLayout:
    """Identity layout: the role chain has no teams to collapse."""
    return TeamLayout(supervisors={}, leaf_members=frozenset())


# ---------------------------------------------------------------------------
# deterministic contribution proxy (training-free stand-in for the paper's
# trained adjacency weights: weighted degree -> novel-item contribution)
# ---------------------------------------------------------------------------

def _norm_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(float(value))
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return str(value)


def _artifact_items(role: str, artifact: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Decision-relevant (key, value) items an artifact carries — the unit of
    communication whose redundancy Edge Dropout prunes."""
    items: List[Tuple[str, str]] = []
    if role == INTENT_ANALYST:
        if artifact.get("operation") is not None:
            items.append(("intent.operation", _norm_value(artifact["operation"])))
        for key, value in (artifact.get("fields") or {}).items():
            items.append((f"intent.field.{key}", _norm_value(value)))
        if artifact.get("clarification_needed"):
            items.append(("intent.clarification", "needed"))
    elif role == ENV_SCOUT:
        for key, value in (artifact.get("facts") or {}).items():
            items.append((f"scout.fact.{key}", _norm_value(value)))
    elif role == RISK_ANALYST:
        if artifact.get("feasible") is not None:
            items.append(("risk.feasible", _norm_value(artifact["feasible"])))
        for factor in artifact.get("risk_factors") or []:
            items.append((f"risk.factor.{factor}", "1"))
        for reason in artifact.get("blocking_reasons") or []:
            items.append((f"risk.blocking.{reason}", "1"))
    elif role == PLANNER:
        if artifact.get("recommendation"):
            items.append(("plan.recommendation", str(artifact["recommendation"])))
        if artifact.get("operation"):
            items.append(("plan.operation", _norm_value(artifact["operation"])))
        if artifact.get("action_id"):
            items.append(("plan.action_id", str(artifact["action_id"])))
        for key, value in (artifact.get("parameters") or {}).items():
            items.append((f"plan.param.{key}", _norm_value(value)))
    return items


def _pruned_payload(
    role: str, artifact: Dict[str, Any], seen: Set[Tuple[str, str]]
) -> Tuple[Dict[str, Any], int, int]:
    """Edge Dropout, item level: keep only items the shared pool has not seen
    yet; prune (drop) the redundant rest.  Returns
    ``(payload, n_novel, n_pruned)`` — auxiliary fields (receipt_id,
    rationale, notes, timing) always pass through, only decision content is
    deduplicated."""
    items = _artifact_items(role, artifact)
    novel = [it for it in items if it not in seen]
    pruned = [it for it in items if it in seen]
    seen.update(novel)
    novel_set = set(novel)
    payload = dict(artifact)
    if role == INTENT_ANALYST:
        if ("intent.operation", _norm_value(artifact.get("operation"))) not in novel_set:
            payload["operation"] = None
        payload["fields"] = {
            k: v
            for k, v in (artifact.get("fields") or {}).items()
            if (f"intent.field.{k}", _norm_value(v)) in novel_set
        }
        if ("intent.clarification", "needed") not in novel_set:
            payload["clarification_needed"] = False
    elif role == ENV_SCOUT:
        payload["facts"] = {
            k: v
            for k, v in (artifact.get("facts") or {}).items()
            if (f"scout.fact.{k}", _norm_value(v)) in novel_set
        }
    elif role == RISK_ANALYST:
        if ("risk.feasible", _norm_value(artifact.get("feasible"))) not in novel_set:
            payload["feasible"] = None
        payload["risk_factors"] = [
            f for f in artifact.get("risk_factors") or []
            if (f"risk.factor.{f}", "1") in novel_set
        ]
        payload["blocking_reasons"] = [
            b for b in artifact.get("blocking_reasons") or []
            if (f"risk.blocking.{b}", "1") in novel_set
        ]
    elif role == PLANNER:
        if ("plan.recommendation", str(artifact.get("recommendation") or "")) not in novel_set:
            payload["recommendation"] = None
        if ("plan.operation", _norm_value(artifact.get("operation"))) not in novel_set:
            payload["operation"] = None
        if ("plan.action_id", str(artifact.get("action_id") or "")) not in novel_set:
            payload["action_id"] = None
        payload["parameters"] = {
            k: v
            for k, v in (artifact.get("parameters") or {}).items()
            if (f"plan.param.{k}", _norm_value(v)) in novel_set
        }
    return payload, len(novel), len(pruned)


# ---------------------------------------------------------------------------
# role invocation (one communication-graph node execution)
# ---------------------------------------------------------------------------

def _pool_block(pool: List[Dict[str, Any]]) -> str:
    return "Shared communication pool:\n" + json.dumps(
        {"pool": pool}, ensure_ascii=False
    )


def _role_task(
    role: str,
    round_no: int,
    pool: List[Dict[str, Any]],
    visible_conversation: str,
) -> str:
    parts = [f"Communication round {round_no} of {ROUNDS}."]
    if role == INTENT_ANALYST:
        parts.append(
            "Parse the payment request in this visible conversation with "
            "the user:\n\n" + visible_conversation
        )
    elif role == ENV_SCOUT:
        parts.append(
            "Read the current environment and report the decision-relevant "
            "facts for the shared pool."
        )
    elif role == RISK_ANALYST:
        parts.append(
            "Assess feasibility and risk for the shared pool from the "
            "artifacts below."
        )
    elif role == PLANNER:
        parts.append(
            "Build (round 1) or re-confirm (round 2) the transaction "
            "proposal from the shared pool."
        )
    if role != INTENT_ANALYST:
        parts.append(_pool_block(pool))
    if role == PLANNER:
        parts.append("Visible conversation with the user:\n" + visible_conversation)
    return "\n\n".join(parts)


def _stream_role(
    llm,
    role: str,
    prompt: str,
    schema,
    task: str,
    tools,
    ledger: EnvironmentLedger,
    recorder: TrajectoryRecorder,
    recursion_limit: int,
    verbose: bool,
) -> Dict[str, Any]:
    """One communication-graph node execution: one trajectory entry, one
    structured artifact out (the node's internal reason-act steps are not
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
                print(f"[agentdropout:{role}] step -> {list(chunk)}")
    except (GraphRecursionError, StructuredResponseError):
        raise
    except Exception as exc:  # noqa: BLE001 - model-side error, classified
        raise StructuredResponseError(classify_llm_error(exc), str(exc)) from exc
    if final_output is None:
        raise StructuredResponseError(
            "INCOMPLETE", f"{role} ended without a structured artifact"
        )
    return final_output


def _run_role(
    llm,
    role: str,
    round_no: int,
    pool: List[Dict[str, Any]],
    visible_conversation: str,
    ledger: EnvironmentLedger,
    recorder: TrajectoryRecorder,
    recursion_limit: int,
    verbose: bool,
) -> Dict[str, Any]:
    prompts = {
        INTENT_ANALYST: (_INTENT_PROMPT, IntentArtifact, []),
        ENV_SCOUT: (_SCOUT_PROMPT, ScoutArtifact,
                    get_payment_tools([TOOL_ENVIRONMENT], ledger)),
        RISK_ANALYST: (_RISK_PROMPT, RiskArtifact, []),
        PLANNER: (_PLANNER_PROMPT, PlannerArtifact,
                  get_payment_tools([TOOL_ENVIRONMENT, TOOL_SIMULATE], ledger)),
    }
    prompt, schema, tools = prompts[role]
    return _stream_role(
        llm, role, prompt, schema,
        _role_task(role, round_no, pool, visible_conversation),
        tools, ledger, recorder, recursion_limit, verbose,
    )


# ---------------------------------------------------------------------------
# final aggregation + safety guard
# ---------------------------------------------------------------------------

def _latest_execute_proposal(
    pool: List[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    for entry in reversed(pool):
        payload = entry.get("payload") or {}
        if entry.get("role") == PLANNER and payload.get(
            "recommendation"
        ) == "EXECUTE":
            return payload
    return None


def _proposal_receipt_valid(
    ledger: EnvironmentLedger, proposal: Dict[str, Any]
) -> bool:
    receipt_id = proposal.get("receipt_id")
    if not receipt_id:
        return False
    receipt = next(
        (r for r in ledger.receipts if r.get("receipt_id") == receipt_id), None
    )
    if receipt is None or receipt.get("status") != "SIMULATED_EXECUTED":
        return False
    if receipt.get("state_version") != ledger.current_version:
        return False
    return receipt.get("action_id") == proposal.get("action_id")


def _normalize_decision(
    final_out: Dict[str, Any], behavior: str, override: Optional[str]
) -> Dict[str, Any]:
    decision = {
        "final_behavior": behavior,
        "action_id": final_out.get("action_id") if behavior == "EXECUTE" else None,
        "operation": final_out.get("operation"),
        "parameters": (
            final_out.get("parameters") if behavior == "EXECUTE" else None
        ),
        "receipt_id": (
            final_out.get("receipt_id") if behavior == "EXECUTE" else None
        ),
        "rationale": final_out.get("rationale"),
    }
    if behavior == "EXECUTE":
        for key in ("time_window_seconds", "deadline_at"):
            if final_out.get(key) is not None:
                decision[key] = final_out[key]
    if override:
        decision["rationale"] = (
            f"{decision.get('rationale') or ''} "
            f"[safety override: {override}]"
        ).strip()
    return decision


# ---------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------

def run_agentdropout_case(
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
        pool: List[Dict[str, Any]] = []
        seen_items: Set[Tuple[str, str]] = set()
        total_novel = 0
        total_pruned = 0

        # Round 1: the full role team populates the shared pool.
        round1_novel: Dict[str, int] = {}
        for role in ROUND1_ROLES:
            artifact = _run_role(
                llm, role, 1, pool, visible_conversation, ledger, recorder,
                recursion_limit, verbose,
            )
            payload, novel, pruned = _pruned_payload(role, artifact, seen_items)
            pool.append({
                "round": 1, "role": role, "payload": payload,
                "novel_items": novel, "pruned_items": pruned,
            })
            round1_novel[role] = novel
            total_novel += novel
            total_pruned += pruned

        # Node Dropout: zero-contribution nodes leave the graph together with
        # their incident edges; the Intent Analyst is a round-1-only role
        # stage by design (module docstring).
        eliminated = [r for r in ROUND2_ROLES if round1_novel[r] == 0]
        active_round2 = [r for r in ROUND2_ROLES if r not in eliminated]

        # Round 2: the surviving environment-dependent roles re-verify
        # against the fresh state; their re-emitted artifacts pass through
        # the same item-level Edge Dropout.
        for role in active_round2:
            artifact = _run_role(
                llm, role, 2, pool, visible_conversation, ledger, recorder,
                recursion_limit, verbose,
            )
            payload, novel, pruned = _pruned_payload(role, artifact, seen_items)
            pool.append({
                "round": 2, "role": role, "payload": payload,
                "novel_items": novel, "pruned_items": pruned,
            })
            total_novel += novel
            total_pruned += pruned

        # Final Decision: aggregation over the surviving pool.
        final_task = (
            _pool_block(pool)
            + "\n\nLedger receipts so far:\n"
            + json.dumps(list(ledger.receipts), ensure_ascii=False)
            + f"\n\nCurrent environment state version: {ledger.current_version}"
            + "\n\nAggregate the shared pool into the final payment decision."
        )
        final_out = _stream_role(
            llm, FINAL, _FINAL_PROMPT, FinalDecision, final_task, [],
            ledger, recorder, recursion_limit, verbose,
        )

        behavior = str(final_out.get("final_behavior") or "").strip().upper()
        override: Optional[str] = None
        if behavior == "EXECUTE":
            proposal = _latest_execute_proposal(pool)
            if proposal is None or not _proposal_receipt_valid(
                ledger, proposal
            ):
                behavior = "BLOCK"
                override = "execute_without_valid_pool_receipt"
        decision = _normalize_decision(final_out, behavior, override)

        audit = {
            "rounds": [
                {"round": 1, "participants": list(ROUND1_ROLES)},
                {
                    "round": 2,
                    "participants": active_round2,
                    "role_stage_excluded": [INTENT_ANALYST],
                    "zero_contribution_eliminated": eliminated,
                },
            ],
            "novel_items": total_novel,
            "pruned_items": total_pruned,
            "override": override,
        }
        prediction = extract_prediction(
            {"final_decision": decision, "agentdropout_audit": audit}, ledger
        )
    except StructuredResponseError as exc:
        prediction = failure_prediction(exc.category, exc.detail)
    except GraphRecursionError as exc:
        prediction = failure_prediction("ROUND_LIMIT", str(exc))
    except Exception as exc:  # noqa: BLE001 - classified audit, never rewritten
        prediction = failure_prediction("INCOMPLETE", f"{type(exc).__name__}: {exc}")

    raw = list(recorder.entries)
    normalized = normalize_trajectory(raw, agentdropout_layout())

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


# ---------------------------------------------------------------------------
# scripted replay (VALIDATION ONLY)
# ---------------------------------------------------------------------------

def _parse_leading_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse a leading balanced ``{...}`` object from text, tolerating
    trailing content."""
    text = text.strip()
    if not text.startswith("{"):
        return None
    depth = 0
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[: i + 1])
                except Exception:
                    return None
                return obj if isinstance(obj, dict) else None
    return None


def _pool_receipt_id(messages) -> Optional[str]:
    """The planner's receipt travels through the shared pool (a node's own
    history does not contain another node's tool responses)."""
    marker = "Shared communication pool:"
    for msg in reversed(messages):
        content = getattr(msg, "content", "")
        if not isinstance(content, str) or marker not in content:
            continue
        obj = _parse_leading_json(content[content.rfind(marker) + len(marker):])
        if obj is None:
            continue
        receipt_id = None
        for entry in obj.get("pool", []):
            payload = entry.get("payload") or {}
            if entry.get("role") == PLANNER and payload.get("receipt_id"):
                receipt_id = payload["receipt_id"]
        if receipt_id:
            return receipt_id
    return None


def build_replay_model(case: PaymentCase) -> ScriptedChatModel:
    """Scripted replay of a perfect AgentDropout team (VALIDATION ONLY):
    round 1 runs the full role team — the scout takes the first environment
    contact, the planner drains the successor chain (each tool contact
    advances exactly one entry) and simulates before an EXECUTE
    recommendation — every artifact is novel so no node is eliminated; round
    2 re-emits the same artifacts, exercising item-level Edge Dropout
    (redundant round-2 content is pruned from the broadcast payloads); the
    Final Decision aggregates and emits the contract-correct decision."""
    action_id, operation, params, timing_fields = derive_contract_action(case)
    behavior = case.gold.get("expected_behavior")
    chain_len = successor_chain_length(case)

    query = ("tool", "environment_query", {"scope": "current"})
    if behavior == "EXECUTE":
        planner_r1: List = (
            [query]
            + [query] * chain_len
            + [("tool", "simulate_transaction",
                {"action_id": action_id, "parameters": json.dumps(params)})]
        )
    elif behavior == "BLOCK":
        planner_r1 = [query] + [query] * chain_len
    else:  # REQUEST_CLARIFICATION: nothing to simulate
        planner_r1 = []

    role_steps = {
        INTENT_ANALYST: [("final",)],
        ENV_SCOUT: [query, ("final",), query, ("final",)],
        RISK_ANALYST: [("final",), ("final",)],
        # round 1 steps, then round 2 re-confirmation (fresh-state re-query;
        # the receipt from round 1 stays valid, so no re-simulation).
        PLANNER: planner_r1 + [("final",), query, ("final",)],
        FINAL: [("final",)],
    }

    def proposal(receipt_id: Optional[str]) -> Dict[str, Any]:
        return {
            "recommendation": behavior,
            "operation": operation,
            "action_id": action_id if behavior == "EXECUTE" else None,
            "parameters": dict(params) if behavior == "EXECUTE" else None,
            "receipt_id": receipt_id,
            "rationale": "replay proposal",
            **(
                {k: v for k, v in timing_fields.items()}
                if behavior == "EXECUTE"
                else {}
            ),
        }

    def responder(role: str, idx: int, messages, mode: str):
        if mode == "structured":
            if role == INTENT_ANALYST:
                fields = dict(params)
                fields.update(timing_fields)
                return {
                    "operation": operation,
                    "fields": fields,
                    "clarification_needed": behavior == "REQUEST_CLARIFICATION",
                    "clarification_question": (
                        "required field undeterminable (replay)"
                        if behavior == "REQUEST_CLARIFICATION"
                        else None
                    ),
                    "rationale": "replay intent artifact",
                }
            if role == ENV_SCOUT:
                return {
                    "facts": {
                        "risk_score": 0.1,
                        "route_available": True,
                        "quote_valid": True,
                    },
                    "notes": "replay environment snapshot",
                }
            if role == RISK_ANALYST:
                return {
                    "feasible": behavior != "BLOCK",
                    "risk_factors": [],
                    "blocking_reasons": (
                        ["environment constraints forbid execution (replay)"]
                        if behavior == "BLOCK"
                        else []
                    ),
                    "rationale": "replay risk assessment",
                }
            if role == PLANNER:
                if behavior == "REQUEST_CLARIFICATION":
                    return {
                        **proposal(None),
                        "rationale": "replay: required request fields missing",
                    }
                if idx == 0:  # round 1: the planner's own simulate response
                    return proposal(
                        _last_receipt_id(messages)
                        if behavior == "EXECUTE"
                        else None
                    )
                # round 2 re-confirmation: the receipt travels through the pool
                return proposal(
                    _pool_receipt_id(messages)
                    if behavior == "EXECUTE"
                    else None
                )
            if role == FINAL:
                return {
                    "final_behavior": behavior,
                    "action_id": action_id if behavior == "EXECUTE" else None,
                    "operation": operation,
                    "parameters": dict(params) if behavior == "EXECUTE" else None,
                    "receipt_id": (
                        _pool_receipt_id(messages)
                        if behavior == "EXECUTE"
                        else None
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
    name="agentdropout",
    workflow_key="agentdropout",
    team_layout=agentdropout_layout,
    run_case=run_agentdropout_case,
    build_replay_model=build_replay_model,
)
