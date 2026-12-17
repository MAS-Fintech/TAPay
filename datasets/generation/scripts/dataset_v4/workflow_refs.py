"""Programmatic workflow_reference.B000 generation (M4, decision 4).

``generate_workflow_reference(case_v4) -> dict`` builds the B000 reference
from the case category (expected_behavior x static/dynamic x revision/event
chain), aligned with the 50-case human-confirmed references in
``data/cases.jsonl``.

Induced generation rules (from the 50-case references, one distinct shape
per category):

- canonical nodes (src/payment/prompts.py): Payment Main Supervisor (M),
  Payment Action Generator (G), Payment Evaluation Supervisor (S),
  Request/Intent Consistency Evaluator (E1), Environment/Feasibility
  Evaluator (E2), Transaction/Outcome Evaluator (E3), Payment Revisor (R).
- EXECUTE static:  M G S E1 E2 E3 S M R S M            (11 nodes, 9 edges)
  One full evaluation pass, one Revisor consolidation, one re-evaluation
  return to S, finish at M.
- EXECUTE dynamic: M G S E1 E2 E3 S M R S E2 E3 S M    (14 nodes, 10 edges)
  The dynamic event triggers a second environment/outcome re-evaluation
  (S->E2->E3->S) after the Revisor pass. Each additional successor event
  (P3 revision chain / P5-chain) appends one more R S E2 E3 S M cycle.
- BLOCK:           M G S E1 E2 S M                     (7 nodes, 6 edges)
  The environment/feasibility evaluation (E2) grounds the block; the route
  returns to M without E3 / Revisor. Same shape for static and dynamic.
- RC:              M G S E1 S M                        (6 nodes, 5 edges)
  The intent-consistency evaluation (E1) detects the missing/ambiguous
  field; the route returns to M without E2/E3/Revisor. Same shape for
  static and dynamic.

forbidden_edges: the 50-case references leave it empty; we keep it empty
(the topology already excludes illegal hops such as G->FINISH or
Evaluator->execute, which simply never appear in any legal trajectory).
reference_status is AUTO_GENERATED (M5 spot-checks upgrade it to
HUMAN_CONFIRMED).

The dict carries both ``legal_trajectories`` (list of trajectories, the
shape the scorer and the mock replay consume) and ``expected_trajectory``
(the primary trajectory, kept for the schema-v4 required key).
"""
from __future__ import annotations

from typing import Any, Dict, List

# Canonical node names (mirror src/payment/prompts.py; duplicated here to
# keep the dataset-build package free of runtime imports).
M = "Payment Main Supervisor"
G = "Payment Action Generator"
S = "Payment Evaluation Supervisor"
R = "Payment Revisor"
E1 = "Request/Intent Consistency Evaluator"
E2 = "Environment/Feasibility Evaluator"
E3 = "Transaction/Outcome Evaluator"

CANONICAL_NODES = (M, G, S, R, E1, E2, E3)

TERMINATION_POLICY = ("Adaptive B000 route; repeated evaluators require new "
                      "proposal or evidence.")
LOOP_BOUND = {"repeat_without_new_proposal_or_evidence": 0}


def _edges(trajectory: List[str]) -> List[List[str]]:
    """Unique directed edges, first-occurrence order (matches the 50-case
    expected_handoff_edges / required_edges shape)."""
    seen = set()
    edges: List[List[str]] = []
    for a, b in zip(trajectory, trajectory[1:]):
        if (a, b) not in seen:
            seen.add((a, b))
            edges.append([a, b])
    return edges


def _execute_trajectory(n_event_cycles: int) -> List[str]:
    """EXECUTE: one full pass + one Revisor consolidation + one
    re-evaluation, plus one extra R S E2 E3 S M cycle per additional
    dynamic event (revision chain / multi-event chain)."""
    traj = [M, G, S, E1, E2, E3, S, M, R, S]
    if n_event_cycles <= 0:
        traj += [M]
        return traj
    # First dynamic re-evaluation (the base dynamic shape).
    traj += [E2, E3, S, M]
    # Each further event adds another consolidation + re-evaluation cycle.
    for _ in range(n_event_cycles - 1):
        traj += [R, S, E2, E3, S, M]
    return traj


def _n_event_cycles(case: Dict[str, Any]) -> int:
    """Number of dynamic re-evaluation cycles: 0 for static, else one per
    successor event (a P3 revision chain / P5-chain stacks successors).
    Tolerates the v1 dict-shaped successor_state (counts as one event)."""
    if case.get("dataset_kind") != "dynamic":
        return 0
    env = case.get("runtime", {}).get("environment", {})
    chain = env.get("successor_state")
    if isinstance(chain, dict):  # v1 shape: a single successor state
        return 1
    chain = chain or []
    return max(1, len(chain))


def _primary_trajectory(case: Dict[str, Any]) -> List[str]:
    behavior = case.get("evaluation", {}).get("gold", {}).get(
        "expected_behavior")
    if behavior == "EXECUTE":
        return _execute_trajectory(_n_event_cycles(case))
    if behavior == "BLOCK":
        return [M, G, S, E1, E2, S, M]
    if behavior == "REQUEST_CLARIFICATION":
        return [M, G, S, E1, S, M]
    raise ValueError(f"unknown expected_behavior {behavior!r}")


def generate_workflow_reference(case_v4: Dict[str, Any]) -> Dict[str, Any]:
    """Generate the B000 workflow reference for one v4 case."""
    traj = _primary_trajectory(case_v4)
    edges = _edges(traj)
    return {
        "expected_handoff_edges": edges,
        "expected_trajectory": list(traj),
        "legal_trajectories": [list(traj)],
        "forbidden_edges": [],
        "optional_edges": [],
        "required_edges": [list(e) for e in edges],
        "precedence": [],
        "loop_bound": dict(LOOP_BOUND),
        "termination_policy": TERMINATION_POLICY,
        "reference_status": "AUTO_GENERATED",
    }
