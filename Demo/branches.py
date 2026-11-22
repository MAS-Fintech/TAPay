"""Fork a saved pre-final checkpoint and run the released TIAA and DBDA on new facts."""
import copy
import hashlib
import json
import math
from payment.hooks import build_hooks
from payment.sira.schema import StructuredIntent
from payment.tiaa.verifier import receipt_bound_to_current
from live_session import LiveLedger, hook_record, show_boundary, show_evidence


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def make_checkpoint(live, decision, intent, policy, evidence):
    snap = {
        "ledger": live.ledger.snapshot(),
        "intent": intent.compact(),
        "conversation": copy.deepcopy(live.conversation),
        "policy": copy.deepcopy(vars(policy)),
        "candidate": copy.deepcopy(decision),
        "evidence": copy.deepcopy(evidence),
    }
    return {"sha256": digest(snap), "snapshot": snap}


class Branch:
    def __init__(self, checkpoint, case, model, console):
        data = checkpoint["snapshot"]
        if digest(data) != checkpoint["sha256"]:
            raise ValueError("检查点校验失败")
        self.out = console
        self.ledger = LiveLedger(case, console)
        self.ledger.restore(data["ledger"])
        self.hooks = build_hooks(False, True, True, model)
        self.hooks.h3.__dict__.update(copy.deepcopy(data["policy"]))
        transcript = "\n".join(x["role"] + ": " + x["content"] for x in data["conversation"])
        self.hooks.h2.configure(
            visible_conversation=transcript, simulation_max_calls=self.ledger.sim_max_calls
        )
        self.intent = StructuredIntent.model_validate(data["intent"])
        self.candidate = copy.deepcopy(data["candidate"])
        self.evidence = copy.deepcopy(data["evidence"])
        self.checked = None

    def environment(self, command, value, identifier=None):
        facts = self.ledger.current_state["facts"]
        if command == "risk":
            risk = float(value)
            if not math.isfinite(risk) or not 0 <= risk <= 1:
                raise ValueError("风险值应在 0–1 之间")
            patch = {"risk_score": risk}
        elif command == "auth" and value in ("on", "off"):
            authorized = value == "on"
            if authorized == facts["approval_present"]:
                raise ValueError("授权已经处于这一状态")
            patch = dict(
                approval_present=authorized,
                payment_authorized=authorized,
                authorization_version=facts.get("authorization_version", 1) + 1,
            )
        else:
            raise ValueError("可用 /auth on|off 或 /risk 数值 [事件编号]")
        id_ = identifier or f"{command}-{self.ledger.current_version+1}"
        tr = self.ledger.advance(id_, "environment", f"{command} {value}", patch)
        self.checked = None
        directive = self.hooks.h3.on_environment_event(
            [id_], tr["previous_facts"], tr["current_facts"], self.intent, chain_exhausted=False
        )
        show_boundary(self.out, self.hooks.h3, tr, directive, stage="branch_environment",
                      intent_input=self.intent is not None)

    def _bound(self, decision):
        action = next(
            (
                a
                for a in self.ledger.current_state["action_catalog"]
                if a["id"] == decision.get("action_id")
            ),
            None,
        )
        cited = next(
            (r for r in self.ledger.receipts if r["receipt_id"] == decision.get("receipt_id")), None
        )
        return bool(
            action
            and cited
            and receipt_bound_to_current(
                cited,
                state_version=self.ledger.current_version,
                intent=self.intent,
                action_id=action["id"],
                params=decision.get("parameters") or {},
                param_spec=action["parameters"],
                execution_context=self.ledger.execution_context(),
            )
        )

    def status(self):
        hist = self.candidate.get("receipt_id")
        for receipt in self.ledger.receipts:
            kind = "receipt" if receipt.get("status") == "SIMULATED_EXECUTED" else "block"
            self.out.emit(
                kind,
                "historical_receipt",
                f"生成时 {receipt.get('status')}  receipt_id={receipt.get('receipt_id')}  "
                f"state_version={receipt.get('state_version')}  total_price={receipt.get('total_price')}",
                receipt=receipt,
            )
        self.out.emit(
            "system",
            "binding",
            f"历史 receipt_id={hist}  bound_now={self._bound(self.candidate)}  "
            f"state_version={self.ledger.current_version}  approval_present={self.ledger.current_state['facts'].get('approval_present')}  "
            f"zone={self.hooks.h3.zone}  event_count={self.hooks.h3.event_count}",
            historical_receipts=self.ledger.receipts,
            bound_now=self._bound(self.candidate),
            binding_receipt_id=hist,
            environment=self.ledger.visible_environment(),
            zone=self.hooks.h3.zone,
        )

    def check(self):
        if self.checked is not None:
            return self.checked
        self.status()
        d = copy.deepcopy(self.candidate)

        def verify(decision, prior):
            return self.hooks.h2.revalidate_final(
                decision,
                self.ledger.receipts,
                self.ledger.current_state,
                intent=self.intent,
                evidence=prior,
                execution_context=self.ledger.execution_context(),
            )

        evidence = self.evidence
        if d["final_behavior"] == "EXECUTE":
            evidence = verify(d, evidence)
            show_evidence(self.out, "分支最终核验", evidence,
                          hook_record("TIAA", "revalidate_final", "branch_check",
                                      reused=evidence is self.evidence, inputs=["SIRA"]))
        boundary_inputs = ["SIRA"] + (["TIAA"] if evidence is not None else [])
        with self.ledger.tool_owner("DBDA"):
            final = self.hooks.h3.decide(
                d, self.ledger.current_state, intent=self.intent, evidence=evidence, ledger=self.ledger
            )
        if final["final_behavior"] == "EXECUTE":
            if final.get("receipt_id") != self.candidate.get("receipt_id"):
                prior = evidence
                evidence = verify(final, prior)
                show_evidence(self.out, "新回执复核", evidence,
                              hook_record("TIAA", "revalidate_final", "branch_receipt",
                                          reused=evidence is prior, inputs=["SIRA"]))
            if (
                not self._bound(final)
                or evidence.get("hard_gate") == "REJECT"
                or evidence.get("semantic_veto")
            ):
                raise RuntimeError("当前执行依据未通过复核；本次分支未完成")
        self.out.emit(
            "H3",
            "final_boundary",
            f"{self.candidate['final_behavior']} → {final['final_behavior']}  "
            + self.hooks.h3.last_adjustment_reason,
            adjustment=self.hooks.h3.last_adjustment_reason,
            hook=hook_record("DBDA", "decide", "branch_check", inputs=boundary_inputs),
        )
        self.checked = {
            "decision": final,
            "state_version": self.ledger.current_version,
            "evidence": evidence,
            "simulations": self.ledger.sim_calls,
            "receipts": copy.deepcopy(self.ledger.receipts),
        }
        return self.checked
