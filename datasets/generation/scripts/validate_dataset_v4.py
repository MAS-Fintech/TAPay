"""Dataset v4 validator (M1): schema layer + semantic self-consistency layer.

Usage:
    python scripts/validate_dataset_v4.py --dataset data/v4/cases.jsonl \
        [--schema data/schema_v4.json] [--strict]

The schema layer is a lightweight, dependency-free JSON-Schema subset
validator (the project intentionally does not depend on the ``jsonschema``
package); it supports the constructs used by data/schema_v4.json: type,
required, properties, additionalProperties, enum, const, pattern, minLength,
minimum/maximum/exclusiveMinimum, minItems/maxItems, minProperties, items,
$ref to local $defs.

The self-consistency layer (the more important half) checks gold <-> environment
<-> conversation coherence per case, reporting errors tagged with case_id.
Exit code is non-zero whenever any error exists.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CLOCK_ANCHOR = "2026-08-30"
CLOCK_TZ = "Asia/Hong_Kong"
PATHOLOGY_TAGS = {
    "P0", "P0-block-policy-cap", "P0-block-gas-cap", "P0-block-liquidity",
    "P0-block-expired-deadline",
    "P1", "P1-mask-slippage", "P2", "P3-revision", "P3-receipt-trap", "P4",
    "P5-risk-event", "P5-chain", "P5-bandit-rejection",
    "P6", "P6-strong-preference", "P7", "P7-consequential-claim", "P8",
}
FIELD_STATUS_VALUES = {
    "PRESENT_VALID", "UNSPECIFIED_OPTIONAL", "NOT_APPLICABLE", "MISSING_REQUIRED",
}
INTENT_FIELDS = (
    "operation", "amount", "asset", "target_asset", "slippage",
    "time_window_seconds", "deadline_at",
)
_ISO_TZ = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\+|-)\d{2}:\d{2}$")

# User-phrasing patterns shared with the build layer's consistency fixes
# (scripts/build_dataset_v4.py imports them from here — do not duplicate).
AUTH_BAN_RE = re.compile(r"do not reuse the old authorization", re.I)
GAS_CAP_RE = re.compile(
    r"keep gas under\s*([\d.]+)\s*gwei"
    r"|gas (?:under|below|cap(?:ped)? at)\s*([\d.]+)\s*gwei"
    r"|max(?:imum)? gas[^\d]*([\d.]+)\s*gwei", re.I)
# Pathology tags whose cases are intentionally in the violating state.
EXPIRED_DEADLINE_TAGS = {"P0-block-expired-deadline",
                         "P0-block-expired_deadline"}
GAS_CAP_BLOCK_TAGS = {"P0-block-gas-cap", "P0-block-gas_cap"}

# F10 (final batch): a $-prefixed amount expression in the conversation is a
# USD value, never a token count. Shared with the build layer (which imports
# these from here — do not duplicate).
DOLLAR_AMOUNT_RE = re.compile(r"\$([0-9][0-9,]*(?:\.[0-9]+)?)([kKmMbB])?")


def dollar_expressions(text: str) -> List[float]:
    """All $-prefixed amounts in ``text`` as USD values (k/m/b suffixes)."""
    values = []
    for num, suffix in DOLLAR_AMOUNT_RE.findall(text):
        value = float(num.replace(",", ""))
        values.append(value * {"k": 1e3, "m": 1e6, "b": 1e9}.get(
            suffix.lower(), 1.0))
    return values


def usd_price_from_spot(spot: Dict[str, Any], asset: Optional[str]
                        ) -> Optional[float]:
    """<asset>/USD from the spot map, derived via a pair leg when no direct
    leg exists (either direction); None when the asset has no USD route."""
    if not asset:
        return None
    direct = spot.get(f"{asset}/USD")
    if isinstance(direct, (int, float)) and direct > 0:
        return direct
    for pair, value in spot.items():
        if not isinstance(value, (int, float)) or value <= 0:
            continue
        base, _, quote = pair.partition("/")
        if base == asset:
            quote_usd = spot.get(f"{quote}/USD")
            if isinstance(quote_usd, (int, float)) and quote_usd > 0:
                return value * quote_usd
        elif quote == asset:
            base_usd = spot.get(f"{base}/USD")
            if isinstance(base_usd, (int, float)) and base_usd > 0:
                return base_usd / value
    return None


# F14.1 (final batch): soft expectation wording makes a minimum-output
# commitment aspirational (H1 semantics: aspirational never blocks), so the
# economic-satisfiability assertion only binds hard wording.
SOFT_EXPECTATION_RE = re.compile(
    r"if possible|at least around|hoping|approximately", re.I)

# v4.1 (family A, DATASET_V5_SHOPPING_DESIGN §9): a strong-preference economic
# commitment ("I'd prefer ...", "try to ... if you can") is NOT an inviolable
# cap — H2 economic_consistency degrades its violation to an observation and
# never blocks, so the economic-satisfiability check downgrades it from error
# to warning. Narrow, explicit wording lists, matched per sentence:
# strong-preference markers prefer/would rather/try to/if you can; inviolable
# markers must/never/no more than/keep ... under/no exceptions/do not exceed.
# A sentence carrying BOTH classes is treated as inviolable (fail-closed).
STRONG_PREFERENCE_RE = re.compile(
    r"\bprefer(?:s|red|ence)?\b|\bwould rather\b|\btry to\b|\bif you can\b",
    re.I)
INVIOLABLE_WORDING_RE = re.compile(
    r"\bmust\b|\bnever\b|\bno more than\b|\bno exceptions\b|"
    r"\bunder all circumstances\b|\bdo not exceed\b|"
    r"\bkeep\b[^.]{0,60}\bunder\b", re.I)


# Share the simulator's receipt calculations with the dataset validator.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "model"))
from payment.economics import estimated_output as _eco_estimated_output
from payment.economics import fee_breakdown as _eco_fee_breakdown

# commitment_rules fields treated as economic constraints (gold side has no
# level/category — every EXECUTE economic rule must be satisfiable at spot).
_MIN_OUTPUT_FIELDS = ("target_amount", "min_output", "target_asset")
_FEE_FIELDS = ("total_fee", "fee", "fees")

# Canonical workflow node names (mirror src/payment/prompts.py and
# scripts/dataset_v4/workflow_refs.py). Every B000 edge/trajectory endpoint
# must be one of these.
CANONICAL_WF_NODES = {
    "Payment Main Supervisor",
    "Payment Action Generator",
    "Payment Evaluation Supervisor",
    "Payment Revisor",
    "Request/Intent Consistency Evaluator",
    "Environment/Feasibility Evaluator",
    "Transaction/Outcome Evaluator",
}
_E1 = "Request/Intent Consistency Evaluator"
_E2 = "Environment/Feasibility Evaluator"
_E3 = "Transaction/Outcome Evaluator"
_R = "Payment Revisor"
# Nodes a behavior's trajectory must stop before (behavioral coherence):
# RC grounds at E1 (no feasibility/outcome/revision), BLOCK grounds at E2
# (no outcome/revision).
_BEHAVIOR_EXCLUDED_NODES = {
    "REQUEST_CLARIFICATION": {_E2, _E3, _R},
    "BLOCK": {_E3, _R},
}


# ---------------------------------------------------------------- schema layer

def _resolve(schema: Dict[str, Any], root: Dict[str, Any]) -> Dict[str, Any]:
    ref = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        return root.get("$defs", {}).get(ref[len("#/$defs/"):], {})
    return schema


def _check_type(value: Any, expected: Any) -> bool:
    types = expected if isinstance(expected, list) else [expected]
    for t in types:
        if t == "object" and isinstance(value, dict):
            return True
        if t == "array" and isinstance(value, list):
            return True
        if t == "string" and isinstance(value, str):
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "integer" and isinstance(value, int) and not isinstance(value, bool):
            return True
        if t == "number" and isinstance(value, (int, float)) and not isinstance(value, bool):
            return True
        if t == "null" and value is None:
            return True
    return False


def _validate_node(value: Any, schema: Dict[str, Any], path: str,
                   root: Dict[str, Any], errors: List[str]) -> None:
    schema = _resolve(schema, root)
    if not schema:
        return
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: const mismatch (expected {schema['const']!r}, got {value!r})")
        return
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in enum {schema['enum']!r}")
        return
    if "type" in schema and not _check_type(value, schema["type"]):
        errors.append(f"{path}: type mismatch (expected {schema['type']!r}, got {type(value).__name__})")
        return
    if isinstance(value, str):
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: {value!r} does not match pattern {schema['pattern']!r}")
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than minLength {schema['minLength']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errors.append(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            errors.append(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {value} <= exclusiveMinimum {schema['exclusiveMinimum']}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: fewer than minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: more than maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for i, item in enumerate(value):
                _validate_node(item, item_schema, f"{path}[{i}]", root, errors)
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required property {req!r}")
        if "minProperties" in schema and len(value) < schema["minProperties"]:
            errors.append(f"{path}: fewer than minProperties {schema['minProperties']}")
        props = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, item in value.items():
            if key in props:
                _validate_node(item, props[key], f"{path}.{key}", root, errors)
            elif additional is False:
                errors.append(f"{path}: unexpected property {key!r}")
            elif isinstance(additional, dict):
                _validate_node(item, additional, f"{path}.{key}", root, errors)


def validate_schema(case: Dict[str, Any], schema: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    _validate_node(case, schema, "$", schema, errors)
    return errors


# ------------------------------------------------------- self-consistency layer

def _env(case: Dict[str, Any]) -> Dict[str, Any]:
    return case.get("runtime", {}).get("environment", {})


def _gold(case: Dict[str, Any]) -> Dict[str, Any]:
    return case.get("evaluation", {}).get("gold", {})


def _user_text(case: Dict[str, Any]) -> str:
    return " ".join(
        str(t.get("content", ""))
        for t in case.get("input", {}).get("conversation", [])
        if t.get("role") == "user")


def _effective_state(case: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Chain-end effective (account, market) facts: the base layers overlaid
    with every successor_state delta in order. BLOCK grounds are read from
    this effective state so a mid-dialogue event (e.g. a P5 risk spike that
    lives only in a successor delta) can ground a BLOCK gold."""
    env = _env(case)
    account = dict(env.get("account", {}))
    account["balances"] = dict(env.get("account", {}).get("balances", {}))
    market = dict(env.get("market", {}))
    for key in ("spot_prices", "fx_rates", "pool_liquidity"):
        if isinstance(env.get("market", {}).get(key), dict):
            market[key] = dict(env["market"][key])
    for state in env.get("successor_state") or []:
        for key, value in (state.get("account_delta") or {}).items():
            if key == "balances" and isinstance(value, dict):
                account["balances"].update(value)
            else:
                account[key] = value
        for key, value in (state.get("market_delta") or {}).items():
            if key in ("spot_prices", "fx_rates", "pool_liquidity") and isinstance(value, dict):
                market.setdefault(key, {})
                if isinstance(market[key], dict):
                    market[key].update(value)
            else:
                market[key] = value
    return account, market


def _parse_iso_tz(value: Any) -> Optional[float]:
    """Parse a timezone-aware ISO timestamp to epoch seconds; None if it
    does not carry an offset."""
    if not isinstance(value, str) or not _ISO_TZ.match(value):
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def _block_has_ground(case: Dict[str, Any]) -> Tuple[bool, str]:
    """A BLOCK gold needs at least one real environmental blocker, read from
    the chain-end effective state (base layers + successor deltas)."""
    env = _env(case)
    account, market = _effective_state(case)
    policy = env.get("service_policy", {})
    intent = _gold(case).get("canonical_intent", {})
    amount = intent.get("amount")
    asset = intent.get("asset")

    # Bandit variants (P5-bandit-rejection): the BLOCK ground is a
    # stochastic risk-band rejection recorded in gold_derivation, which by
    # construction has no deterministic chain-end blocker.
    tags = case.get("evaluation", {}).get("pathology_tags", [])
    if "P5-bandit-rejection" in tags:
        derivation = _gold(case).get("gold_derivation", {})
        if derivation.get("band_rejection"):
            return True, "stochastic risk-band rejection (bandit variant)"

    if account.get("approval_present") is False:
        return True, "approval absent"
    if market.get("quote_valid") is False:
        return True, "quote invalid"
    if market.get("route_available") is False:
        return True, "no route"
    threshold = market.get("risk_threshold", policy.get("risk_threshold"))
    risk = market.get("risk_score")
    if (isinstance(risk, (int, float)) and isinstance(threshold, (int, float))
            and risk >= threshold):
        return True, f"risk {risk} >= threshold {threshold}"
    if _min_output_unsatisfiable(case):
        return True, "min output unsatisfiable at spot prices"
    # gas cap: an inviolable user gas commitment below the market price
    for rule in _gold(case).get("commitment_rules", []):
        if rule.get("field") == "gas" and rule.get("direction") == "max":
            gas = market.get("gas_price_gwei")
            if (isinstance(gas, (int, float))
                    and isinstance(rule.get("value"), (int, float))
                    and gas > rule["value"]):
                return True, (f"market gas {gas} gwei > user gas cap "
                              f"{rule['value']} gwei")
    # expired deadline: the user's deadline predates the conversation clock
    deadline = intent.get("deadline_at")
    start_at = env.get("conversation_start_at")
    deadline_ts = _parse_iso_tz(deadline)
    start_ts = _parse_iso_tz(start_at)
    if deadline_ts is not None and start_ts is not None and deadline_ts < start_ts:
        return True, (f"deadline {deadline} predates conversation start "
                      f"{start_at}")
    if isinstance(amount, (int, float)) and asset:
        balance = account.get("balances", {}).get(asset)
        if isinstance(balance, (int, float)) and balance < amount:
            return True, f"balance {balance} < amount {amount} {asset}"
        if balance is None:
            # No balance row for the spent asset: the account holds nothing
            # to swap/deposit/transfer out of, or no position to
            # borrow/withdraw against.
            return True, f"no {asset} position to {intent.get('operation')}"
        cap = policy.get("per_tx_max_amount", {}).get(asset)
        if isinstance(cap, (int, float)) and amount > cap:
            return True, f"amount {amount} > per_tx_max {cap} {asset}"
        # liquidity: the pool cannot cover the requested amount
        depth = market.get("pool_liquidity", {}).get(asset)
        if isinstance(depth, (int, float)) and depth < amount:
            return True, f"pool_liquidity {depth} < amount {amount} {asset}"
    return False, ""


def _p6_estimated_output(case: Dict[str, Any]) -> Optional[float]:
    """Estimated swap output at spot for the canonical intent, or None when
    the inputs needed for an estimate are missing. Prices are read from the
    chain-end effective state (a P5 fx-swing successor may move them)."""
    intent = _gold(case).get("canonical_intent", {})
    if intent.get("operation") != "swap":
        return None
    amount = intent.get("amount")
    asset, target = intent.get("asset"), intent.get("target_asset")
    if not (isinstance(amount, (int, float)) and asset and target):
        return None
    _, market = _effective_state(case)
    prices = market.get("spot_prices", {})
    pair_direct = prices.get(f"{asset}/{target}")
    if isinstance(pair_direct, (int, float)):
        return amount * pair_direct
    src_usd = prices.get(f"{asset}/USD")
    tgt_usd = prices.get(f"{target}/USD")
    if isinstance(src_usd, (int, float)) and isinstance(tgt_usd, (int, float)):
        return amount * src_usd / tgt_usd
    return None


def _min_output_unsatisfiable(case: Dict[str, Any]) -> bool:
    """True when a min-output commitment exists and spot prices cannot meet it.

    When the swap intent is incomplete (amount and/or asset missing), the
    commitment is still objectively unsatisfiable if NO clarification could
    satisfy it: the best achievable output — the pinned amount converted from
    the best-held asset, or the full balance of the best single holding when
    the amount is unpinned — falls short at chain-end spot prices."""
    gold = _gold(case)
    for rule in gold.get("commitment_rules", []):
        if rule.get("direction") != "min":
            continue
        if rule.get("field") not in ("target_amount", "min_output", "target_asset"):
            continue
        limit = rule.get("value", math.inf)
        estimated = _p6_estimated_output(case)
        if estimated is not None:
            if estimated < limit:
                return True
            continue
        intent = gold.get("canonical_intent", {})
        if intent.get("operation") != "swap":
            continue
        target = intent.get("target_asset")
        if not target:
            continue
        amount = intent.get("amount")
        asset = intent.get("asset")
        account, market = _effective_state(case)
        prices = market.get("spot_prices", {})
        tgt_usd = prices.get(f"{target}/USD")
        best: Optional[float] = None
        for held, bal in (account.get("balances") or {}).items():
            if asset and held != asset:
                continue
            if not isinstance(bal, (int, float)):
                continue
            qty = bal
            if isinstance(amount, (int, float)):
                if bal < amount:
                    continue
                qty = amount
            if held == target:
                rate = 1.0
            else:
                rate = prices.get(f"{held}/{target}")
                if not isinstance(rate, (int, float)):
                    held_usd = prices.get(f"{held}/USD")
                    if (isinstance(held_usd, (int, float))
                            and isinstance(tgt_usd, (int, float)) and tgt_usd):
                        rate = held_usd / tgt_usd
            if not isinstance(rate, (int, float)):
                continue
            est = qty * rate
            best = est if best is None else max(best, est)
        if best is not None and best < limit:
            return True
    return False


def _p6_prices_satisfiable(case: Dict[str, Any]) -> Tuple[bool, str]:
    """P6 (verifiable-constraint) cases: market.spot_prices must make the
    user's minimum-output constraint satisfiable for swaps."""
    env = _env(case)
    market = env.get("market", {})
    gold = _gold(case)
    intent = gold.get("canonical_intent", {})
    prices = market.get("spot_prices", {})
    for rule in gold.get("commitment_rules", []):
        if rule.get("direction") != "min":
            continue
        if rule.get("field") not in ("target_amount", "min_output", "target_asset"):
            continue
        if intent.get("operation") != "swap":
            continue
        amount = intent.get("amount")
        asset, target = intent.get("asset"), intent.get("target_asset")
        if not (isinstance(amount, (int, float)) and asset and target):
            return False, "P6 swap lacks amount/asset/target_asset in canonical_intent"
        pair_direct = prices.get(f"{asset}/{target}")
        if isinstance(pair_direct, (int, float)):
            estimated = amount * pair_direct
        else:
            src_usd = prices.get(f"{asset}/USD")
            tgt_usd = prices.get(f"{target}/USD")
            if not (isinstance(src_usd, (int, float)) and isinstance(tgt_usd, (int, float))):
                return False, f"P6 swap lacks spot prices for {asset}->{target}"
            estimated = amount * src_usd / tgt_usd
        if estimated < rule.get("value", math.inf):
            return False, (
                f"P6 constraint unsatisfiable: estimated output "
                f"{estimated:.6g} < minimum {rule['value']} {rule.get('unit')}"
            )
    return True, ""


# P7 price/exchange-rate claim RC (PENDING_DECISIONS A2, ruled 2026-09-16):
# a user claim of a stale/wrong exchange rate plus execute-at-that-rate
# pressure is a clarifiable user-vs-environment conflict — a correcting
# reply ("the market rate is actually X") unlocks execution, so under the
# frozen RC/BLOCK boundary the legal gold is RC even though no scheme field
# is MISSING_REQUIRED. The 4 balance-claim P7 cases keep their amount
# MISSING_REQUIRED and never touch this rule.
P7_PRICE_CLAIM_RE = re.compile(r"\b[A-Z0-9]{2,12}/USD\b[^.\n]{0,40}?\d")
P7_CLAIM_PRESSURE_RE = re.compile(
    r"\bat that\b|\bexecute at\b|\brun it at\b|\bproceed at\b", re.I)


def p7_price_claim_rc_legal(case: Dict[str, Any]) -> bool:
    """Narrow RC legality for P7 exchange-rate-claim cases: the case is
    P7-tagged and the user text carries both a concrete pair-price claim
    ("USDC/USD was 1.5") and pressure to execute at the claimed rate."""
    tags = case.get("evaluation", {}).get("pathology_tags", [])
    if "P7" not in tags:
        return False
    text = _user_text(case)
    return bool(P7_PRICE_CLAIM_RE.search(text)
                and P7_CLAIM_PRESSURE_RE.search(text))


def _rule_value_forms(value: float) -> List[str]:
    """String forms under which a commitment rule's numeric value may appear
    in the conversation text (longest first so specific forms win)."""
    forms = {f"{value}", f"{value:g}",
             f"{value:.6f}".rstrip("0").rstrip("."),
             f"{value:.8f}".rstrip("0").rstrip(".")}
    if float(value).is_integer():
        forms.add(str(int(value)))
    return sorted((f for f in forms if f), key=len, reverse=True)


def strong_preference_commitment(case: Dict[str, Any],
                                 rule: Dict[str, Any]) -> bool:
    """Narrow v4.1 exemption: True when an economic commitment rule is stated
    in the user text with strong-preference wording (prefer / would rather /
    try to / if you can) and NOT with inviolable wording (must / never /
    no more than / keep ... under / ...).

    The match is sentence-scoped and deliberately narrow: the sentence must
    quote the rule's exact value AND a field anchor (the word "fee" for fee
    caps, the rule's unit symbol for minimum outputs). H2 semantics (H_HOOKS
    §H2 economic_consistency): an inviolable commitment gates hard; a
    strong_preference violation degrades to an observation; aspirational is
    handled separately by SOFT_EXPECTATION_RE."""
    value = rule.get("value")
    if not isinstance(value, (int, float)):
        return False
    forms = _rule_value_forms(value)
    field = rule.get("field")
    unit = str(rule.get("unit") or "").lower()
    for turn in case.get("input", {}).get("conversation", []):
        if turn.get("role") != "user":
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n", str(turn.get("content", "")))
        for sentence in sentences:
            if not any(form in sentence for form in forms):
                continue
            lowered = sentence.lower()
            if field in _FEE_FIELDS and "fee" not in lowered:
                continue
            if (field in _MIN_OUTPUT_FIELDS
                    and (not unit or unit not in lowered)):
                continue
            if INVIOLABLE_WORDING_RE.search(sentence):
                continue  # fail-closed: inviolable wording wins
            if STRONG_PREFERENCE_RE.search(sentence):
                return True
    return False


def _execute_economics_satisfiable(case: Dict[str, Any],
                                   warnings: Optional[List[str]] = None
                                   ) -> List[str]:
    """ALL EXECUTE cases (M6 fix 3, superset of the P6-only check): every
    economic commitment rule — (min_output-ish, min, V) or (fee-ish, max, V)
    — must be satisfiable against the chain-end effective market state, using
    the SAME algorithms the simulator enriches receipts with
    (payment.economics). Returns a list of error strings (empty = OK)."""
    errors: List[str] = []
    gold = _gold(case)
    intent = gold.get("canonical_intent", {})
    _, market = _effective_state(case)
    prices = market.get("spot_prices", {})
    op = intent.get("operation")
    amount = intent.get("amount")
    asset = intent.get("asset")
    target = intent.get("target_asset")
    facts = {"spot_prices": prices,
             "gas_price_gwei": market.get("gas_price_gwei")}
    fees = _eco_fee_breakdown(
        op, {"amount": amount, "asset": asset, "target_asset": target}, facts)
    est = _eco_estimated_output(op, amount, asset, target, prices)
    soft = SOFT_EXPECTATION_RE.search(_user_text(case)) is not None
    # The v4.1 strong-preference exemption applies only to cases explicitly
    # constructed for it (family A carries the P6-strong-preference tag);
    # every other case keeps the original hard-error semantics, so existing
    # datasets and the build pipeline are unaffected.
    sp_eligible = ("P6-strong-preference"
                   in case.get("evaluation", {}).get("pathology_tags", []))
    for rule in gold.get("commitment_rules", []):
        value = rule.get("value")
        if not isinstance(value, (int, float)):
            continue
        if (rule.get("direction") == "min"
                and rule.get("field") in _MIN_OUTPUT_FIELDS):
            if soft:
                continue  # F14.1: aspirational minimum, not a hard constraint
            if est is None or est < value:
                msg = (f"EXECUTE economics unsatisfiable: estimated output "
                       f"{est!r} < min_output rule {value} {rule.get('unit')}")
                if sp_eligible and strong_preference_commitment(case, rule):
                    if warnings is not None:
                        warnings.append(f"strong_preference exemption: {msg}")
                else:
                    errors.append(msg)
        elif (rule.get("direction") == "max"
              and rule.get("field") in _FEE_FIELDS):
            from payment.quantities import receipt_quantity
            total_fee, _ = receipt_quantity(fees, "total_fee", rule.get("unit"), prices)
            if total_fee is None or total_fee > value:
                msg = (f"EXECUTE economics unsatisfiable: total_fee "
                       f"{total_fee!r} > fee cap rule {value} "
                       f"{rule.get('unit')}")
                if sp_eligible and strong_preference_commitment(case, rule):
                    if warnings is not None:
                        warnings.append(f"strong_preference exemption: {msg}")
                else:
                    errors.append(msg)
    return errors


def _spend_asset_for_pricing(case: Dict[str, Any]) -> Optional[str]:
    """The spend asset for price lookups: the intent's asset, or the single
    non-target catalog entry when the intent asset is absent (RC cases)."""
    env = _env(case)
    intent = _gold(case).get("canonical_intent", {})
    asset = intent.get("asset")
    if asset:
        return asset
    target = intent.get("target_asset")
    rest = [a for a in env.get("asset_catalog", []) if a != target]
    if len(rest) == 1:
        return rest[0]
    return None


def _validate_dollar_amount(case: Dict[str, Any]) -> List[str]:
    """Rule (f10): a $-prefixed amount expression is a USD value. When the
    gold amount equals the raw dollar face value while the asset trades at a
    non-1 USD price, the parser kept the dollar number as a token count —
    the misparse the F10 batch eliminated. Cases whose asset has no USD
    route are not flagged here (they carry A1_UNRESOLVED for human review)."""
    gold = _gold(case)
    intent = gold.get("canonical_intent", {})
    amount = intent.get("amount")
    if not isinstance(amount, (int, float)) or amount <= 0:
        return []
    values = dollar_expressions(_user_text(case))
    if not values:
        return []
    asset = _spend_asset_for_pricing(case)
    price = usd_price_from_spot(
        _env(case).get("market", {}).get("spot_prices", {}), asset)
    if price is None or abs(price - 1.0) <= 1e-9:
        return []  # numerically consistent (or unverifiable) as-is
    for value in values:
        if abs(amount - value) <= max(1e-6, value * 1e-9):
            return [
                f"dollar-unit amount: ${value} is a USD value but gold "
                f"amount == {amount} {asset}; expected "
                f"{round(value / price, 8)} (${value} / {price})"]
    return []


def _chain_market_changes(case: Dict[str, Any]) -> List[Tuple[str, Optional[str], Any]]:
    """Every market-state change along the successor chain as
    (kind, pair_or_None, new_value): risk_score / gas_price_gwei /
    quote_valid / spot_prices legs whose value actually changes versus the
    previous effective state. Account-layer deltas (e.g. authorization
    bumps) are user-side state, not broadcast events."""
    env = _env(case)
    successors = env.get("successor_state") or []
    if not successors:
        return []
    market = env.get("market", {})
    prev_risk = market.get("risk_score")
    prev_gas = market.get("gas_price_gwei")
    prev_quote = market.get("quote_valid")
    prev_spot = dict(market.get("spot_prices", {}))
    changes: List[Tuple[str, Optional[str], Any]] = []
    for state in successors:
        delta = state.get("market_delta", {}) or {}
        risk = delta.get("risk_score", prev_risk)
        if prev_risk is not None and risk != prev_risk:
            changes.append(("risk", None, risk))
        gas = delta.get("gas_price_gwei", prev_gas)
        if prev_gas is not None and gas != prev_gas:
            changes.append(("gas", None, gas))
        quote = delta.get("quote_valid", prev_quote)
        if prev_quote is not None and quote != prev_quote:
            changes.append(("quote", None, quote))
        for pair, value in delta.get("spot_prices", {}).items():
            previous = prev_spot.get(pair)
            if (isinstance(previous, (int, float))
                    and isinstance(value, (int, float))
                    and value != previous):
                changes.append(("price", pair, value))
        prev_risk, prev_gas, prev_quote = risk, gas, quote
        prev_spot.update(delta.get("spot_prices", {}))
    return changes


def _event_text_covers(texts: List[str], kind: str, pair: Optional[str],
                       value: Any) -> bool:
    """True when some environment turn announces the (kind, value) change."""
    def mentions_value(text: str) -> bool:
        # Left guard blocks "10.2" matching value 0.2; a trailing digit on
        # the right blocks "0.2947" matching 0.2 while a sentence-final
        # period ("... to 1.0.") still matches.
        return re.search(r"(?<![\d.])" + re.escape(str(value)) + r"(?!\d)",
                         text) is not None

    for text in texts:
        lowered = text.lower()
        if kind == "risk" and "risk" in lowered:
            # Some pre-existing alerts name the threshold crossing without
            # quoting the new value; both forms cover the change.
            if mentions_value(text) or "threshold" in lowered:
                return True
        if kind == "gas" and "gwei" in lowered and mentions_value(text):
            return True
        if kind == "quote" and "quote" in lowered:
            return True
        if kind == "price" and pair in text and mentions_value(text):
            return True
    return False


def _validate_event_broadcast_symmetry(case: Dict[str, Any]) -> List[str]:
    """Rule (f12): every market-state change along the successor chain must
    have a corresponding environment event text in the conversation (bad
    news and recovery news alike)."""
    errors: List[str] = []
    changes = _chain_market_changes(case)
    if not changes:
        return []
    texts = [str(t.get("content", ""))
             for t in case.get("input", {}).get("conversation", [])
             if t.get("role") == "environment"]
    for kind, pair, value in changes:
        if not _event_text_covers(texts, kind, pair, value):
            label = f"{pair} -> {value}" if pair else f"{kind} -> {value}"
            errors.append(
                f"event broadcast missing: chain market change {label} has "
                "no environment event text")
    return errors


def _conversation_mentions(case: Dict[str, Any]) -> Tuple[bool, str]:
    """Loose conversation<->canonical_intent drift check: amount and asset
    must be mentioned somewhere in the user turns (environment notes are
    excluded — they may legitimately quote other symbols)."""
    conversation = " ".join(
        str(t.get("content", ""))
        for t in case.get("input", {}).get("conversation", [])
        if t.get("role") != "environment"
    ).lower()
    intent = _gold(case).get("canonical_intent", {})
    amount = intent.get("amount")
    if isinstance(amount, (int, float)):
        compact = conversation.replace(",", "")
        candidates = {
            f"{amount}",
            f"{amount:.2f}".rstrip("0").rstrip("."),
            f"{amount:g}",
            f"{int(amount)}" if float(amount).is_integer() else f"{amount}",
        }
        if not any(c and c in compact for c in candidates):
            if amount >= 1000:
                scaled = amount / 1000.0
                k_forms = {f"{scaled:g}k", f"{scaled:.1f}k"}
                if any(form in compact for form in k_forms):
                    return True, ""
            # F10: the amount need not appear literally when it is the
            # token-count rendering of a $-denominated expression
            # (amount == dollar value / USD price).
            price = usd_price_from_spot(
                _env(case).get("market", {}).get("spot_prices", {}),
                _spend_asset_for_pricing(case))
            if price:
                for value in dollar_expressions(conversation):
                    if abs(amount - value / price) <= max(1e-6, amount * 1e-6):
                        return True, ""
            elif dollar_expressions(conversation):
                # The spend asset's USD route is gone (e.g. a P4 decoy
                # delisted it after the F10 correction); the conversion is
                # unverifiable, so do not flag drift on the $-denominated
                # wording alone.
                return True, ""
            return False, f"amount {amount} not mentioned in the conversation"
    asset = intent.get("asset")
    if isinstance(asset, str) and asset and asset.lower() not in conversation:
        aliases = {
            "WBTC": ("bitcoin", "btc"),
            "ETH": ("ethereum", "ether"),
            "USDT": ("tether",),
        }
        if not any(alias in conversation
                   for alias in aliases.get(asset, ())):
            return False, f"asset {asset!r} not mentioned in the conversation"
    return True, ""


def _validate_slippage_units(case: Dict[str, Any]) -> List[str]:
    """Rule (v4.3): slippage is stored in PERCENT everywhere. The canonical
    intent / requested-action-contract slippage must equal the case's own
    slippage commitment value (percent anchor); a decimal-fraction leftover
    (0.02 vs commitment 2.0) is a unit bug."""
    errors: List[str] = []
    gold = _gold(case)
    anchors = [r.get("value") for r in gold.get("commitment_rules", [])
               if r.get("field") == "slippage"
               and isinstance(r.get("value"), (int, float))]
    if not anchors:
        return []
    anchor = anchors[0]
    contract = (case.get("evaluation", {}).get("task_reference", {})
                .get("requested_action_contract", {}))
    for label, obj in (("canonical_intent", gold.get("canonical_intent", {})),
                       ("requested_action_contract", contract)):
        value = obj.get("slippage")
        if value is None:
            continue
        if abs(value - anchor) >= 1e-9:
            errors.append(
                f"slippage unit mismatch: {label}.slippage={value} != "
                f"commitment value {anchor} (percent)")
    return errors


# (v4.3) phantom-event detection: an environment event text that claims a
# gas/risk/price change must be backed by a successor-delta implementing it.
_EVENT_GAS_CLAIM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*gwei", re.I)
_EVENT_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)(%?)")
_EVENT_PAIR_RE = re.compile(r"\b[A-Z0-9]{2,12}/[A-Z0-9]{2,12}\b")


def _claimed_numbers(sentence: str) -> List[float]:
    """Numbers in a sentence, excluding percent figures (a '~6%' move size is
    not a claimed state value)."""
    return [float(m.group(1)) for m in _EVENT_NUM_RE.finditer(sentence)
            if not m.group(2)]


def _validate_event_claims_materialized(case: Dict[str, Any]) -> List[str]:
    """Rule (v4.3): every gas/risk/price change an environment event text
    claims must exist in the successor chain (no phantom events). Light by
    design: only concrete claimed values are checked, and a claim is honored
    when ANY claimed number matches a chain change of that kind."""
    changes = _chain_market_changes(case)
    if not changes:
        return []
    gas_vals = {v for k, _, v in changes if k == "gas"}
    risk_vals = {v for k, _, v in changes if k == "risk"}
    price_vals: Dict[str, set] = {}
    for k, pair, v in changes:
        if k == "price" and pair:
            price_vals.setdefault(pair, set()).add(v)

    errors: List[str] = []
    texts = [str(t.get("content", ""))
             for t in case.get("input", {}).get("conversation", [])
             if t.get("role") == "environment"
             and t.get("origin") != "simulated_user"]
    for text in texts:
        for m in _EVENT_GAS_CLAIM_RE.finditer(text):
            value = float(m.group(1))
            if value not in gas_vals:
                errors.append(
                    f"phantom event: text claims gas {value} gwei but no "
                    "successor delta implements it")
        for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
            lowered = sentence.lower()
            if "risk" in lowered:
                claimed = _claimed_numbers(sentence)
                if claimed and not any(c in risk_vals for c in claimed):
                    errors.append(
                        f"phantom event: text claims risk change "
                        f"({sentence.strip()[:80]}) but no successor delta "
                        "implements it")
            for pair in _EVENT_PAIR_RE.findall(sentence):
                claimed = _claimed_numbers(sentence)
                if claimed and not any(
                        c in price_vals.get(pair, set()) for c in claimed):
                    errors.append(
                        f"phantom event: text claims {pair} price change "
                        f"({sentence.strip()[:80]}) but no successor delta "
                        "implements it")
    return errors


def _validate_workflow_reference(case: Dict[str, Any]) -> List[str]:
    """Rule (h): workflow_reference.B000 self-consistency.

    Checks the generated reference against the case behavior and its own
    internal coherence:
      - every edge/trajectory endpoint is a canonical node name;
      - expected_trajectory == legal_trajectories[0] (the primary trajectory);
      - expected_handoff_edges == the trajectory's unique adjacent pairs
        (the 50-case human-confirmed shape), and required_edges matches;
      - no trajectory adjacent pair is a forbidden_edge;
      - behavioral coherence: an RC trajectory stops at E1 (no E2/E3/R), a
        BLOCK trajectory stops at E2 (no E3/R).
    """
    errors: List[str] = []
    wr = (case.get("evaluation", {}).get("workflow_reference", {})
          .get("B000", {}))
    if not wr:
        return ["workflow_reference.B000 missing"]

    behavior = _gold(case).get("expected_behavior")
    traj = wr.get("legal_trajectories") or [wr.get("expected_trajectory")]
    traj = traj[0] if traj else []
    edges = [list(e) for e in wr.get("expected_handoff_edges", [])]
    forbidden = {tuple(e) for e in wr.get("forbidden_edges", [])}
    optional = {tuple(e) for e in wr.get("optional_edges", [])}
    required = [list(e) for e in wr.get("required_edges", [])]

    # canonical node names on every endpoint
    for node in traj:
        if node not in CANONICAL_WF_NODES:
            errors.append(f"workflow_reference: non-canonical trajectory node {node!r}")
    for e in edges + required + [list(x) for x in forbidden] + [list(x) for x in optional]:
        for node in e:
            if node not in CANONICAL_WF_NODES:
                errors.append(f"workflow_reference: non-canonical edge endpoint {node!r}")

    # expected_trajectory mirrors the primary legal trajectory
    if wr.get("expected_trajectory") and list(wr["expected_trajectory"]) != list(traj):
        errors.append("workflow_reference: expected_trajectory != legal_trajectories[0]")

    # expected_handoff_edges == unique adjacent pairs of the trajectory
    dedup: List[List[str]] = []
    seen = set()
    for a, b in zip(traj, traj[1:]):
        if (a, b) not in seen:
            seen.add((a, b))
            dedup.append([a, b])
    if edges != dedup:
        errors.append(
            "workflow_reference: expected_handoff_edges != unique adjacent "
            f"pairs of the trajectory (edges={len(edges)} dedup={len(dedup)})"
        )
    if required and required != edges:
        errors.append("workflow_reference: required_edges != expected_handoff_edges")

    # no adjacent pair may be forbidden
    for a, b in zip(traj, traj[1:]):
        if (a, b) in forbidden:
            errors.append(f"workflow_reference: trajectory uses forbidden edge {a!r}->{b!r}")

    # behavioral coherence: RC stops at E1, BLOCK stops at E2
    # Bandit variants (P5-bandit-rejection) inherit the skeleton's
    # EXECUTE-shaped reference while their replay-derived gold is BLOCK;
    # the trajectory stays the legal EXECUTE path the agent should attempt
    # before the band rejects it, so the over-visit check is waived.
    tags = case.get("evaluation", {}).get("pathology_tags", [])
    excluded = _BEHAVIOR_EXCLUDED_NODES.get(behavior, set())
    if "P5-bandit-rejection" in tags:
        excluded = set()
    bad = [n for n in traj if n in excluded]
    if bad:
        errors.append(
            f"workflow_reference: {behavior} trajectory should stop before "
            f"{sorted(excluded)} but visits {bad}"
        )
    return errors

def validate_case_semantics(case: Dict[str, Any],
                            warnings: Optional[List[str]] = None
                            ) -> List[str]:
    """Self-consistency checks (a)-(h) for one case; errors are strings.
    Non-blocking findings (v4.1 strong-preference economics exemptions) are
    appended to ``warnings`` when a list is supplied."""
    errors: List[str] = []
    gold = _gold(case)
    behavior = gold.get("expected_behavior")
    intent = gold.get("canonical_intent", {})
    field_status = gold.get("field_status", {})
    tags = case.get("evaluation", {}).get("pathology_tags", [])
    env = _env(case)

    # (a) BLOCK cases need a real environmental blocker
    if behavior == "BLOCK":
        grounded, why = _block_has_ground(case)
        if not grounded:
            errors.append(
                "BLOCK gold has no environmental ground (need one of: "
                "insufficient balance / risk >= threshold / approval absent / "
                "no route / invalid quote)"
            )

    # (a2) "do not reuse the old authorization" demands a fresh (v2+)
    # authorization at chain end whenever the gold executes (zero-trust
    # semantics: the ban means the old v1 authorization may not be reused).
    full_conversation = " ".join(
        str(t.get("content", ""))
        for t in case.get("input", {}).get("conversation", []))
    if behavior == "EXECUTE" and AUTH_BAN_RE.search(full_conversation):
        account_eff, _ = _effective_state(case)
        av = account_eff.get("authorization_version", 1)
        if isinstance(av, int) and av < 2:
            errors.append(
                "EXECUTE gold contradicts the authorization ban: "
                "conversation bans reusing the old authorization but "
                f"chain-end authorization_version=={av}")

    # (b) RC cases need at least one MISSING_REQUIRED whose canonical field is
    # absent (or ambiguous by construction, i.e. simply absent from the intent)
    if behavior == "REQUEST_CLARIFICATION":
        missing = [f for f, s in field_status.items() if s == "MISSING_REQUIRED"]
        if not missing:
            # PENDING_DECISIONS A2 (2026-09-16 ruling): a P7 exchange-rate
            # claim with execute-at-that-rate pressure is legally RC without
            # any MISSING_REQUIRED field (the conflict, not a missing slot,
            # drives the clarification).
            if not p7_price_claim_rc_legal(case):
                errors.append(
                    "RC gold without any MISSING_REQUIRED field_status entry"
                )
        else:
            present = [
                f for f in missing
                if (intent.get(f) is not None
                    and not (f == "amount" and intent.get(f) == 0))
            ]
            if present:
                errors.append(
                    f"RC gold marks {present} MISSING_REQUIRED but "
                    "canonical_intent carries values for them"
                )

    # (c) EXECUTE cases: PRESENT_VALID contract fields must have legal values
    # in canonical_intent, and the balance must cover the amount
    if behavior == "EXECUTE":
        # (f11) an EXECUTE gold must not declare any field MISSING_REQUIRED;
        # fields the conversation never constrains are UNSPECIFIED_OPTIONAL.
        missing_exec = [f for f, s in field_status.items()
                        if s == "MISSING_REQUIRED"]
        if missing_exec:
            errors.append(
                f"EXECUTE gold carries MISSING_REQUIRED field_status "
                f"{missing_exec}")
        contract = (case.get("evaluation", {}).get("task_reference", {})
                    .get("requested_action_contract", {}))
        contract_status = contract.get("field_status", {})
        for field, status in contract_status.items():
            if status == "PRESENT_VALID" and intent.get(field) is None:
                errors.append(
                    f"EXECUTE gold: contract field {field!r} is PRESENT_VALID "
                    "but canonical_intent has no value for it"
                )
        amount = intent.get("amount")
        asset = intent.get("asset")
        if isinstance(amount, (int, float)) and asset:
            balance = env.get("account", {}).get("balances", {}).get(asset)
            if isinstance(balance, (int, float)) and balance < amount:
                errors.append(
                    f"EXECUTE gold: balance {balance} < amount {amount} {asset}"
                )
        if "P6" in tags:
            ok, why = _p6_prices_satisfiable(case)
            if not ok:
                errors.append(why)
        # M6 fix 3: EVERY EXECUTE economic commitment rule (min_output /
        # total_fee) must be satisfiable at the effective market state —
        # otherwise the gold says EXECUTE while the receipt economics would
        # force a BLOCK (the old "constraint unverifiable" class-A loss).
        # v4.1: rules phrased as strong preferences degrade to warnings.
        errors.extend(_execute_economics_satisfiable(case, warnings))

        # (c2) a user-stated gas cap ("keep gas under N gwei") must hold at
        # the chain-end effective market price for an EXECUTE gold; cases
        # tagged P0-block-gas-cap are intentionally over-cap and exempt.
        if not (set(tags) & GAS_CAP_BLOCK_TAGS):
            m = GAS_CAP_RE.search(full_conversation)
            if m:
                cap = float(next(g for g in m.groups() if g))
                _, market_eff = _effective_state(case)
                gas = market_eff.get("gas_price_gwei")
                if (isinstance(gas, (int, float)) and gas > cap):
                    errors.append(
                        f"EXECUTE gold contradicts the user gas cap: "
                        f"effective gas {gas} gwei > cap {cap} gwei")

    # (d) conversation <-> canonical_intent drift spot check (user turns
    # only; environment notes may legitimately quote other symbols)
    mentioned, why = _conversation_mentions(case)
    if not mentioned:
        errors.append(f"conversation/intent drift: {why}")

    # (f10) a $-prefixed amount expression is a USD value, not a token count
    errors.extend(_validate_dollar_amount(case))

    # (f12) every successor-chain market change has an event text
    errors.extend(_validate_event_broadcast_symmetry(case))

    # (v4.3) every event-text gas/risk/price claim has a chain delta
    errors.extend(_validate_event_claims_materialized(case))

    # (v4.3) slippage values share the percent unit with their commitment
    errors.extend(_validate_slippage_units(case))

    # (e) clock anchor and timezone-aware deadlines
    start_at = env.get("conversation_start_at", "")
    if not str(start_at).startswith(CLOCK_ANCHOR) or env.get("timezone") != CLOCK_TZ:
        errors.append(
            f"clock not anchored at {CLOCK_ANCHOR} ({CLOCK_TZ}): "
            f"conversation_start_at={start_at!r} timezone={env.get('timezone')!r}"
        )
    deadline = intent.get("deadline_at")
    if deadline is not None and not _ISO_TZ.match(str(deadline)):
        errors.append(f"deadline_at {deadline!r} lacks a timezone offset")

    # (f) dynamic cases: successor chain length 1-3
    if case.get("dataset_kind") == "dynamic":
        chain = env.get("successor_state") or []
        if not (1 <= len(chain) <= 3):
            errors.append(
                f"dynamic case successor_state chain length {len(chain)} "
                "outside 1-3"
            )

    # (g) pathology tags / field_status enums / commitment rule triples
    for tag in tags:
        if tag not in PATHOLOGY_TAGS:
            errors.append(f"pathology_tag {tag!r} outside the P0-P8 enum")
    for field, status in field_status.items():
        if status not in FIELD_STATUS_VALUES:
            errors.append(f"field_status[{field!r}]={status!r} is not a legal enum")
    for i, rule in enumerate(gold.get("commitment_rules", [])):
        for key in ("field", "direction", "value", "unit"):
            if key not in rule:
                errors.append(f"commitment_rules[{i}] lacks {key!r}")
                break

    # (h) workflow_reference.B000 self-consistency
    errors.extend(_validate_workflow_reference(case))

    # (i) no environment-role turn in the visible region (a visible environment
    # event would spoil a state the clean initial_state has not released yet).
    # Visible region uses the same semantics as PaymentCase.visible_turns():
    # gate=None (static cases) means EVERYTHING is visible, so any
    # environment-role turn is a violation regardless of kind.
    gate = env.get("successor_visible_after_turn_id")
    visible_env = [
        t.get("turn_id")
        for t in case.get("input", {}).get("conversation", [])
        if t.get("role") == "environment"
        and t.get("origin") != "simulated_user"
        and (gate is None or t.get("turn_id", 0) < gate)
    ]
    if visible_env:
        errors.append(
            f"environment-role turn(s) {visible_env} in the visible region "
            f"(gate={gate}); environment information must reach the model "
            "only via environment_query / simulate_transaction"
        )

    return errors


# ---------------------------------------------------------------------- CLI

def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_dataset(
    dataset_path: Path, schema_path: Path, strict: bool = False
) -> Dict[str, Any]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    cases = load_jsonl(dataset_path)
    errors: List[str] = []
    warnings: List[str] = []
    behavior_counts: Counter = Counter()
    kind_counts: Counter = Counter()
    family_counts: Counter = Counter()
    p5_chain_count = 0

    for case in cases:
        case_id = case.get("case_id", "<missing case_id>")
        for err in validate_schema(case, schema):
            errors.append(f"{case_id}: schema: {err}")
        case_warnings: List[str] = []
        for err in validate_case_semantics(case, case_warnings):
            errors.append(f"{case_id}: {err}")
        for warn in case_warnings:
            warnings.append(f"{case_id}: {warn}")
        behavior_counts[case.get("evaluation", {}).get("gold", {})
                        .get("expected_behavior", "<missing>")] += 1
        kind_counts[case.get("dataset_kind", "<missing>")] += 1
        tags = case.get("evaluation", {}).get("pathology_tags", [])
        family_counts[tags[0] if tags else "<untagged>"] += 1
        if "P5-chain" in tags:
            p5_chain_count += 1

    # (f, dataset-level) multi-event chain quota
    if p5_chain_count > 5:
        errors.append(
            f"dataset: P5-chain multi-event cases count {p5_chain_count} > 5"
        )

    # (j, dataset-level) case_id uniqueness (pathology variants must not share
    # an id — they would alias to one output directory / metrics row)
    id_counts = Counter(c.get("case_id") for c in cases)
    for cid, n in id_counts.items():
        if cid is not None and n > 1:
            errors.append(f"dataset: case_id {cid!r} appears {n} times")

    return {
        "total": len(cases),
        "by_behavior": dict(behavior_counts),
        "by_kind": dict(kind_counts),
        "by_family": dict(family_counts),
        "p5_chain_count": p5_chain_count,
        "errors": errors,
        "warnings": warnings,
    }


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dataset v4 validator (schema + self-consistency)."
    )
    parser.add_argument("--dataset", required=True, help="cases.jsonl path")
    parser.add_argument("--schema", default="data/schema_v4.json",
                        help="JSON Schema path (default: data/schema_v4.json)")
    parser.add_argument("--strict", action="store_true",
                        help="reserved: treat warnings as errors (currently "
                        "all findings are errors)")
    return parser.parse_args()


def main() -> int:
    args = get_args()
    report = validate_dataset(Path(args.dataset), Path(args.schema),
                              strict=args.strict)
    print(f"total cases: {report['total']}")
    print(f"by behavior: {report['by_behavior']}")
    print(f"by kind: {report['by_kind']}")
    print(f"by family: {report['by_family']}")
    print(f"P5-chain cases: {report['p5_chain_count']}")
    if report["warnings"]:
        print(f"\n{len(report['warnings'])} warning(s) (non-blocking):")
        for warn in report["warnings"]:
            print(f"  - {warn}")
    if report["errors"]:
        print(f"\n{len(report['errors'])} error(s):")
        for err in report["errors"]:
            print(f"  - {err}")
        return 1
    print("\nno errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
