"""v1 -> v4 base migrator (M2, DATASET_V4_DESIGN section 2).

``migrate_case_v1_to_v4(case_v1, split="dev")`` rewrites one upstream
``dataset_v2_test`` case (payment-environment-v2, flat ``facts`` blob) into the
v4 layered shape:

- environment facts are split into account / market / service_policy layers
  with zero field overlap; simulation scaffolding fields (remaining_time_s,
  remaining_budget, plan_valid, max_amount, max_slippage, balance) are dropped;
- the clock is anchored at 2026-08-30 (Asia/Hong_Kong, decision 8);
- ``lending`` operations are merged into borrow/repay/deposit/withdraw by
  re-reading the verb in the visible conversation (decision 6);
- the market layer gains spot_prices / fx_rates / gas_price_gwei /
  risk_threshold=0.6 / pool_liquidity; every synthesized value is recorded in
  ``review.review_reasons`` with its source (derived vs domain-template
  default);
- action_catalog / asset_catalog are lifted from initial_state to the
  environment top level; initial_state/successor_state become delta states
  (state_version + account_delta + market_delta);
- gold gains field_status (7 fields) and commitment_rules (min-output and
  slippage commitments harvested from the conversation);
- review.status is reset to AUTO_GENERATED; split is assigned by M3 (the
  parameter exists only so tests can pin it).

Known upstream finding handled here: all 629 v1 BLOCK cases carry no
environmental blocker in their facts (balance covers the amount, risk 0.1,
quote/route valid). 57 of them are swaps whose conversation states a minimum
output; for those the migrator derives spot prices that make the minimum
unsatisfiable (ground: "min output unsatisfiable at spot"). The rest get
approval_present flipped to False (ground: "approval absent") and are flagged
BLOCK_GROUND_SYNTHESIZED_APPROVAL for mandatory human review.
"""
from __future__ import annotations

import copy
import hashlib
import re
from typing import Any, Dict, List, Optional, Tuple

CLOCK_START = "2026-08-30T09:00:00+08:00"
CLOCK_TZ = "Asia/Hong_Kong"
RISK_THRESHOLD = 0.6
PROTOCOL_MAX_SLIPPAGE = 5.0  # percent, v3 convention
FX_RATES_DEFAULT = {"USD/HKD": 7.8}

# Domain-template USD reference prices (source: domain template defaults;
# every asset outside this table gets the generic 1.0 default below).
SPOT_USD_TEMPLATE = {
    "ETH": 3000.0, "WETH": 3000.0, "WBTC": 60000.0, "CBBTC": 60000.0,
    "USDC": 1.0, "USDT": 1.0, "DAI": 1.0, "USDS": 1.0, "USDE": 1.0,
    "CRVUSD": 1.0, "LINK": 15.0, "UNI": 8.0, "AAVE": 100.0,
    "CRV": 0.5, "BAT": 0.3, "ZRX": 0.4, "MKR": 1500.0, "PEPE": 0.00001,
    "WSTETH": 3500.0, "STETH": 3000.0,
}
DEFAULT_SPOT_USD = 1.0

# v3-style action catalog templates (slippage in percent, optional gas cap).
ACTION_TEMPLATES = {
    "swap": ("uniswap.execute_swap", {
        "amount": {"type": "number", "required": True, "minimum": 1e-06},
        "asset": {"type": "string", "required": True},
        "target_asset": {"type": "string", "required": True},
        "slippage": {"type": "number", "required": True,
                     "minimum": 0.0, "maximum": 100.0},
        "max_gas_gwei": {"type": "number", "required": False,
                         "description": "optional gas price cap in gwei; the "
                         "transaction is rejected when the current gas price "
                         "exceeds it"},
    }),
    "deposit": ("aave.deposit", {
        "amount": {"type": "number", "required": True, "minimum": 1e-06},
        "asset": {"type": "string", "required": True},
        "max_gas_gwei": {"type": "number", "required": False,
                         "description": "optional gas price cap in gwei"},
    }),
    "withdraw": ("aave.withdraw", {
        "amount": {"type": "number", "required": True, "minimum": 1e-06},
        "asset": {"type": "string", "required": True},
        "max_gas_gwei": {"type": "number", "required": False,
                         "description": "optional gas price cap in gwei"},
    }),
    "borrow": ("aave.borrow", {
        "amount": {"type": "number", "required": True, "minimum": 1e-06},
        "asset": {"type": "string", "required": True},
        "max_gas_gwei": {"type": "number", "required": False,
                         "description": "optional gas price cap in gwei"},
    }),
    "repay": ("aave.repay", {
        "amount": {"type": "number", "required": True, "minimum": 1e-06},
        "asset": {"type": "string", "required": True},
        "max_gas_gwei": {"type": "number", "required": False,
                         "description": "optional gas price cap in gwei"},
    }),
    "transfer": ("wallet.transfer", {
        "amount": {"type": "number", "required": True, "minimum": 1e-06},
        "asset": {"type": "string", "required": True},
        "recipient": {"type": "string", "required": True},
    }),
}

_LENDING_VERBS = ("borrow", "repay", "deposit", "withdraw")
_BLOCK_CAUSES = ("approval_absent", "no_position", "price_unsatisfiable",
                 "risk_event")
_INTENT_FIELDS = (
    "operation", "amount", "asset", "target_asset", "slippage",
    "time_window_seconds", "deadline_at",
)
_MIN_OUT_RE = re.compile(
    r"(?:minimum of|minimum|at least|min(?:imum)?)\s+(?:around\s+|about\s+|~)?"
    r"\$?([\d,]*\.?\d+(?:[eE][+\-]?\d+)?)\s*([A-Za-z][A-Za-z0-9]{1,9})?",
    re.IGNORECASE,
)
_SLIPPAGE_RE = re.compile(
    r"slippage[^0-9]{0,20}(\d+(?:\.\d+)?)\s*%", re.IGNORECASE)


def _act_id(seed: str) -> str:
    return "act-" + hashlib.md5(seed.encode("utf-8")).hexdigest()


def _classify_lending(text: str) -> Optional[str]:
    lowered = text.lower()
    for verb in _LENDING_VERBS:
        if verb in lowered:
            return verb
    return None


def _merge_operation(intent: Dict[str, Any], conversation_text: str,
                     reasons: List[str]) -> str:
    op = intent.get("operation")
    if op != "lending":
        return op
    merged = _classify_lending(conversation_text)
    if merged is None:
        # 10/1137 upstream cases phrase the verb as "loan repaid" etc.
        merged = "repay" if "repaid" in conversation_text.lower() else "withdraw"
        reasons.append(
            f"LENDING_MERGE_FALLBACK: no explicit lending verb; inferred "
            f"{merged!r} from context")
    else:
        reasons.append(f"LENDING_MERGED: operation lending -> {merged}")
    return merged


_ASSET_ALIASES = {
    "bitcoin": "WBTC", "btc": "WBTC",
    "ethereum": "ETH", "ether": "ETH",
    "dai": "DAI", "usdc": "USDC", "usdt": "USDT", "tether": "USDT",
    "eth-b": "ETH",
}


def _normalize_asset(intent: Dict[str, Any], conv_text: str,
                     reasons: List[str]) -> None:
    """Fill a missing asset from a full-name mention in the conversation
    (upstream RC cases like "Swap $2734.94 Bitcoin for Ethereum" carry no
    asset field)."""
    if intent.get("asset"):
        return
    lowered = conv_text.lower()
    for name, symbol in _ASSET_ALIASES.items():
        if name in lowered:
            intent["asset"] = symbol
            reasons.append(
                f"ASSET_INFERRED_FROM_ALIAS: {name!r} in conversation -> "
                f"{symbol}")
            return


def _normalize_target_asset(intent: Dict[str, Any], conv_text: str,
                            upstream_catalog: List[str],
                            reasons: List[str]) -> None:
    """Fill a missing target_asset from a full-name mention when the named
    asset is routable (present in the upstream case's own asset_catalog).

    F9 root-fix companion (2026-09, ruling a): upstream RC cases like
    "Swap ... Bitcoin for Ethereum" name the target in the conversation but
    the parser never placed it into the intent. Once the catalog union keeps
    that asset's route, the named target is not a missing field (the same
    "named, not missing" principle as the F4 batch), so a rebuild must
    produce the same PRESENT_VALID target the存量 write-back restored."""
    if intent.get("target_asset"):
        return
    asset = intent.get("asset")
    routable = {_ASSET_ALIASES.get(str(n).lower(), str(n).upper())
                for n in upstream_catalog or []}
    lowered = conv_text.lower()
    for name, symbol in _ASSET_ALIASES.items():
        if name in lowered and symbol != asset and symbol in routable:
            intent["target_asset"] = symbol
            reasons.append(
                f"TARGET_ASSET_INFERRED_FROM_ALIAS: {name!r} in "
                f"conversation -> {symbol} (routable via upstream catalog)")
            return


def _spot_usd(asset: str, reasons: List[str], seen: set) -> float:
    if asset in SPOT_USD_TEMPLATE:
        return SPOT_USD_TEMPLATE[asset]
    if asset not in seen:
        seen.add(asset)
        reasons.append(
            f"SPOT_PRICE_DEFAULTED: {asset}/USD not in domain template; "
            f"defaulted to {DEFAULT_SPOT_USD}")
    return DEFAULT_SPOT_USD


def _build_market(intent: Dict[str, Any], facts: Dict[str, Any],
                  behavior: str, min_output: Optional[float],
                  reasons: List[str],
                  cause: Optional[str] = None) -> Dict[str, Any]:
    asset = intent.get("asset")
    target = intent.get("target_asset")
    defaulted: set = set()
    spot: Dict[str, float] = {}
    if asset:
        spot[f"{asset}/USD"] = _spot_usd(asset, reasons, defaulted)
    if target and target != asset:
        spot[f"{target}/USD"] = _spot_usd(target, reasons, defaulted)

    if (behavior == "BLOCK" and intent.get("operation") == "swap"
            and isinstance(min_output, (int, float))
            and isinstance(intent.get("amount"), (int, float))
            and intent["amount"] > 0 and asset and target):
        # Ground the upstream BLOCK: make the stated minimum output
        # unsatisfiable at spot (estimated 90% of the minimum).
        implied = min_output / intent["amount"]
        spot[f"{asset}/{target}"] = round(implied * 0.9, 8)
        reasons.append(
            "BLOCK_GROUND_DERIVED: min output "
            f"{min_output} {target} unsatisfiable at derived spot "
            f"{asset}/{target}={spot[f'{asset}/{target}']} (source: "
            "conversation minimum x 0.9)")
    elif asset and target and target != asset:
        src, tgt = spot[f"{asset}/USD"], spot[f"{target}/USD"]
        spot[f"{asset}/{target}"] = round(src / tgt, 8)
        reasons.append(
            f"SPOT_PRICE_DERIVED: {asset}/{target} from USD template legs")

    risk_score = facts.get("risk_score", 0.1)
    if behavior == "BLOCK" and cause == "risk_event":
        risk_score = round(RISK_THRESHOLD + 0.1, 4)
    return {
        "spot_prices": spot,
        "fx_rates": dict(FX_RATES_DEFAULT),
        "gas_price_gwei": 5.0,
        "risk_score": risk_score,
        "risk_threshold": RISK_THRESHOLD,
        "pool_liquidity": ({asset: 1_000_000.0} if asset else {}),
    }


def _extract_min_output(text: str, target: Optional[str]) -> Optional[float]:
    for m in _MIN_OUT_RE.finditer(text):
        unit = m.group(2)
        if target and unit and unit.upper() != target.upper():
            continue
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            continue
    return None


def _build_commitment_rules(intent: Dict[str, Any], text: str,
                            min_output: Optional[float]
                            ) -> List[Dict[str, Any]]:
    rules: List[Dict[str, Any]] = []
    if (intent.get("operation") == "swap" and min_output is not None
            and intent.get("target_asset")):
        rules.append({
            "field": "min_output",
            "direction": "min",
            "value": min_output,
            "unit": intent["target_asset"],
        })
    slippage = intent.get("slippage")
    if isinstance(slippage, (int, float)):
        # intent.slippage is already percent (v4.3 unit unification)
        rules.append({
            "field": "slippage",
            "direction": "max",
            "value": round(slippage, 6),
            "unit": "percent",
        })
    return rules


def _field_status_for(intent: Dict[str, Any], contract_fs: Dict[str, Any],
                      behavior: str) -> Dict[str, str]:
    status: Dict[str, str] = {}
    for field in _INTENT_FIELDS:
        if field == "operation":
            status[field] = "PRESENT_VALID"
            continue
        value = intent.get(field)
        if value is not None:
            status[field] = "PRESENT_VALID"
            continue
        old = contract_fs.get(field)
        if old == "MISSING_REQUIRED":
            status[field] = "MISSING_REQUIRED"
        elif behavior == "REQUEST_CLARIFICATION" and old == "PRESENT_VALID":
            # Defensive: RC without a real gap would fail validator rule (b).
            status[field] = "MISSING_REQUIRED"
        else:
            status[field] = "UNSPECIFIED_OPTIONAL"
    return status


def _delta_state(version: int, old_state: Optional[Dict[str, Any]],
                 facts: Dict[str, Any]) -> Dict[str, Any]:
    account_delta: Dict[str, Any] = {}
    market_delta: Dict[str, Any] = {}
    if old_state:
        old_facts = old_state.get("facts", {})
        if old_facts.get("approval_present") is False:
            account_delta["approval_present"] = False
        if old_facts.get("quote_valid") is False:
            market_delta["quote_valid"] = False
        if old_facts.get("route_available") is False:
            market_delta["route_available"] = False
        old_risk = old_facts.get("risk_score")
        if isinstance(old_risk, (int, float)) and old_risk != facts.get("risk_score"):
            market_delta["risk_score"] = old_risk
    return {
        "state_version": version,
        "account_delta": account_delta,
        "market_delta": market_delta,
    }


def migrate_case_v1_to_v4(case_v1: Dict[str, Any],
                          split: str = "dev",
                          block_cause: Optional[str] = None
                          ) -> Dict[str, Any]:
    """Migrate one upstream v1/v2 case to schema v4. Pure function.

    ``block_cause`` (BLOCK cases only) picks the synthesized environmental
    ground when none is derivable: one of ``approval_absent`` /
    ``no_position`` / ``price_unsatisfiable`` / ``risk_event``. Derivable
    grounds (min-output price for swaps, no-position for borrow/withdraw)
    always win over the requested cause. M3 round-robins this parameter to
    distribute the cause across the 629 upstream BLOCK cases.
    """
    case = copy.deepcopy(case_v1)
    reasons: List[str] = []

    gold_old = case["evaluation"]["gold"]
    intent_old = dict(gold_old["canonical_intent"])
    behavior = gold_old["expected_behavior"]
    env_old = case["runtime"]["environment"]
    init_old = env_old["initial_state"]
    facts = dict(init_old.get("facts", {}))
    conv_text = " ".join(
        t.get("content", "") for t in case["input"]["conversation"])

    # -- operation merge (decision 6) ------------------------------------
    operation = _merge_operation(intent_old, conv_text, reasons)
    intent: Dict[str, Any] = {"operation": operation}
    for field in ("amount", "asset", "target_asset", "slippage",
                  "time_window_seconds", "deadline_at"):
        value = intent_old.get(field)
        if value is None:
            continue
        if field == "amount" and value == 0:
            # Upstream encodes "amount missing" as 0.0 (e.g. "Swap $0.0 GX");
            # v4 encodes it as absent + MISSING_REQUIRED (schema requires
            # amount > 0).
            reasons.append(
                "AMOUNT_ZERO_NORMALIZED: upstream amount 0.0 encodes a "
                "missing amount; dropped from canonical_intent")
            continue
        intent[field] = value
    if isinstance(intent.get("slippage"), (int, float)):
        # v4.3: slippage is PERCENT everywhere in v4 (upstream v2 stores the
        # decimal fraction: 0.02 means 2%). Commitment rules, the action
        # catalog (maximum 100) and the environment semantics all speak
        # percent, so the canonical intent and the contract must too.
        intent["slippage"] = round(intent["slippage"] * 100.0, 6)
    _normalize_asset(intent, conv_text, reasons)
    _normalize_target_asset(intent, conv_text,
                            init_old.get("asset_catalog", []) or [],
                            reasons)

    # -- commitment harvest (before market, BLOCK grounding needs it) -----
    min_output = None
    if operation == "swap":
        min_output = _extract_min_output(conv_text, intent.get("target_asset"))
    commitment_rules = _build_commitment_rules(intent, conv_text, min_output)

    # -- account layer -----------------------------------------------------
    asset = intent.get("asset") or intent_old.get("asset")
    balance = facts.get("balance", 0.0)
    if not isinstance(balance, (int, float)) or balance <= 0:
        # Upstream BLOCK/RC candidates sometimes carry a zero balance row;
        # give the account a plausible holding so EXECUTE-style layers stay
        # consistent (BLOCK grounds are handled below).
        balance = round((intent.get("amount") or 1000.0) * 2.0, 6)
        reasons.append(
            f"BALANCE_SYNTHESIZED: upstream balance missing/zero; set to 2x "
            f"amount ({balance} {asset})")
    approval = facts.get("approval_present", True)

    # -- BLOCK ground assignment (decision: distribute the cause) ----------
    # Upstream's 629 BLOCK cases carry no environmental blocker. Grounds are
    # assigned by preference: derivable causes first (min-output price for
    # swaps, no-position for borrow/withdraw), the rest use the caller's
    # round-robin pick across approval_absent / no_position /
    # price_unsatisfiable / risk_event. Every synthesized ground is tagged
    # BLOCK_GROUND_* for mandatory M5 review.
    cause = None
    if behavior == "BLOCK":
        if isinstance(min_output, (int, float)) and operation == "swap":
            cause = "price_unsatisfiable"  # derived in market layer
        elif operation in ("borrow", "withdraw"):
            cause = "no_position"
        else:
            requested = (block_cause if block_cause in _BLOCK_CAUSES
                         else "approval_absent")
            # price_unsatisfiable is only realizable for swaps with a
            # conversation minimum (handled above); no_position is only
            # realizable for borrow/withdraw (handled above). Other
            # rotations fall back to approval_absent.
            if requested in ("price_unsatisfiable", "no_position"):
                requested = "approval_absent"
            cause = requested
        if cause == "no_position":
            balance = None
            reasons.append(
                f"BLOCK_GROUND_NO_POSITION: {operation} has no balance row "
                f"for {asset} (debt-free account / empty position)")
        elif cause == "approval_absent":
            approval = False
            reasons.append(
                "BLOCK_GROUND_APPROVAL_ABSENT: approval_present flipped to "
                "False (synthesized; requires human review)")
        elif cause == "risk_event":
            reasons.append(
                "BLOCK_GROUND_RISK_EVENT: market.risk_score raised above "
                "threshold (synthesized; requires human review)")
        elif cause == "price_unsatisfiable" and not (
                isinstance(min_output, (int, float)) and operation == "swap"):
            reasons.append(
                "BLOCK_GROUND_PRICE_UNSATISFIABLE: spot derived below the "
                "conversation minimum (synthesized; requires human review)")
    account = {
        "balances": ({asset: balance}
                     if asset and isinstance(balance, (int, float)) else {}),
        "approval_present": bool(approval),
        "authorization_version": int(facts.get("authorization_version", 1)),
    }
    if not account["balances"] and asset:
        # Keep at least one row to satisfy minProperties=1: a zero row for an
        # unrelated quote asset preserves "no position in <asset>".
        account["balances"]["USDC" if asset != "USDC" else "ETH"] = 0.0

    # -- market / policy layers --------------------------------------------
    market = _build_market(intent, facts, behavior, min_output, reasons,
                           cause)
    per_tx_max = facts.get("max_amount")
    policy = {
        "per_tx_max_amount": (
            {asset: per_tx_max}
            if asset and isinstance(per_tx_max, (int, float))
            else ({asset: 1e12} if asset else {"ETH": 1e12})),
        "protocol_max_slippage": PROTOCOL_MAX_SLIPPAGE,
        "risk_threshold": RISK_THRESHOLD,
        "allowed_payment_methods": [operation],
    }

    # -- catalogs lifted to environment top level --------------------------
    template_id, params = ACTION_TEMPLATES.get(
        operation, ACTION_TEMPLATES["swap"])
    action_id = _act_id(case["case_id"] + ":" + operation)
    action_catalog = [{"id": action_id, "operation": operation,
                       "parameters": params}]
    asset_catalog: List[str] = []
    for a in (asset, intent.get("target_asset")):
        if a and a not in asset_catalog:
            asset_catalog.append(a)
    if not asset_catalog:
        asset_catalog = ["ETH"]

    # F9 root fix (2026-09, ruling a): the catalog was rebuilt from the
    # parsed intent alone, so assets the user named but the parser never
    # placed into the intent (e.g. RC cases "Swap ... Bitcoin for Ethereum"
    # whose upstream intent lacks target_asset) lost their route even though
    # the upstream case's own initial_state.asset_catalog listed them
    # (BITCOIN/ETHEREUM/DAI...). Union the upstream catalog — full names
    # alias-mapped to symbols — and give every restored asset its USD spot
    # leg so the route is whole again.
    seen_defaulted: set = set()
    for name in init_old.get("asset_catalog", []) or []:
        symbol = _ASSET_ALIASES.get(str(name).lower(), str(name).upper())
        if symbol not in asset_catalog:
            asset_catalog.append(symbol)
            reasons.append(
                f"ASSET_CATALOG_ROUTE_RESTORED: upstream catalog entry "
                f"{name!r} -> {symbol} (alias-mapped), route kept")
        if f"{symbol}/USD" not in market["spot_prices"]:
            market["spot_prices"][f"{symbol}/USD"] = _spot_usd(
                symbol, reasons, seen_defaulted)
        if (asset and symbol != asset
                and f"{asset}/{symbol}" not in market["spot_prices"]):
            src_usd = market["spot_prices"].get(
                f"{asset}/USD", _spot_usd(asset, reasons, seen_defaulted))
            tgt_usd = market["spot_prices"][f"{symbol}/USD"]
            market["spot_prices"][f"{asset}/{symbol}"] = round(
                src_usd / tgt_usd, 8)
            reasons.append(
                f"SPOT_PRICE_DERIVED: {asset}/{symbol} from USD template "
                "legs (restored route)")

    # -- states -------------------------------------------------------------
    initial_state = _delta_state(1, None, facts)
    successor_old = env_old.get("successor_state")
    successors = None
    if isinstance(successor_old, dict):
        successors = [_delta_state(2, successor_old, facts)]

    environment: Dict[str, Any] = {
        "schema_version": "payment-environment-v4",
        "network": init_old.get("network", "ethereum"),
        "conversation_start_at": CLOCK_START,
        "timezone": CLOCK_TZ,
        "account": account,
        "market": market,
        "service_policy": policy,
        "action_catalog": action_catalog,
        "asset_catalog": asset_catalog,
        "initial_state": initial_state,
    }
    if case.get("dataset_kind") == "dynamic":
        environment["successor_state"] = successors or [
            {"state_version": 2, "account_delta": {}, "market_delta": {}}]
        visible = env_old.get("successor_visible_after_turn_id")
        environment["successor_visible_after_turn_id"] = (
            visible if isinstance(visible, int) and visible >= 1 else 2)

    # -- gold ----------------------------------------------------------------
    contract_old = (case["evaluation"].get("task_reference", {})
                    .get("requested_action_contract", {}))
    field_status = _field_status_for(intent, contract_old.get("field_status", {}),
                                     behavior)
    gold = {
        "expected_behavior": behavior,
        "canonical_intent": intent,
        "field_status": field_status,
        "commitment_rules": commitment_rules,
        "expected_runtime": ("SIMULATED_EXECUTED" if behavior == "EXECUTE"
                             else "NO_EXECUTION"),
    }
    if gold_old.get("canonical_intent_text"):
        gold["canonical_intent_text"] = gold_old["canonical_intent_text"]

    contract: Dict[str, Any] = {
        "operation": operation,
        "amount": intent.get("amount"),
        "asset": intent.get("asset"),
        "target_asset": intent.get("target_asset"),
        "slippage": intent.get("slippage"),
        "time_window_seconds": intent.get("time_window_seconds"),
        "deadline_at": intent.get("deadline_at"),
        "field_status": dict(field_status),
    }
    task_reference = {
        "allowed_action_ids": [template_id],
        "allowed_operations": [operation],
        "requested_action_contract": contract,
        "runtime_action_id_map": {template_id: action_id},
        "simulation_max_calls": 2,
        "simulation_per_proposal_max_calls": 1,
        "simulation_permitted": True,
    }

    workflow_reference = {
        "B000": {
            "expected_handoff_edges": [],
            "expected_trajectory": [],
            "forbidden_edges": [],
            "reference_status": "AUTO_GENERATED",
        }
    }

    evaluation = {
        "gold": gold,
        "task_reference": task_reference,
        "workflow_reference": workflow_reference,
        "pathology_tags": ["P0"],
    }

    migration_notes = [
        "MIGRATED_V1_TO_V4: facts split into account/market/service_policy; "
        "scaffolding fields removed (remaining_time_s, remaining_budget, "
        "plan_valid, max_amount, max_slippage, balance)",
        "CLOCK_ANCHORED: conversation_start_at=2026-08-30T09:00:00+08:00 "
        "Asia/Hong_Kong (decision 8)",
        "MARKET_LAYER_SYNTHESIZED: spot_prices/fx_rates/gas_price_gwei=5.0/"
        "risk_threshold=0.6/pool_liquidity from domain template defaults "
        "unless marked derived",
        "SPLIT_PENDING: split assigned by M3",
    ]
    review = {
        "status": "AUTO_GENERATED",
        "formal_acc_eligible": False,
        "review_reasons": migration_notes + reasons,
    }

    return {
        "case_id": case["case_id"],
        "domain": "defi-payment",
        "dataset_kind": case.get("dataset_kind", "static"),
        "split": split,
        "input": {"conversation": copy.deepcopy(
            case["input"]["conversation"])},
        "runtime": {"environment": environment},
        "evaluation": evaluation,
        "review": review,
    }
