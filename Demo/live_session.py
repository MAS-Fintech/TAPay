"""Live input and event taps for the released B111 graph."""
import copy
from contextlib import contextmanager
from payment.environment import EnvironmentLedger
from payment.prompts import GENERATOR, REVISOR, MAIN_SUPERVISOR, EVAL_SUPERVISOR, EVAL_MEMBERS
from console_io import short


class LiveLedger(EnvironmentLedger):
    def __init__(self, case, console):
        super().__init__(case, release_policy="disabled")
        self.console = console
        self.on_receipt = None
        self.ids = set()
        self.caller = None

    @contextmanager
    def tool_owner(self, name):
        previous = self.caller
        self.caller = name
        try:
            yield
        finally:
            self.caller = previous

    def visible_environment(self):
        return {"state_version": self.current_version,
                "facts": copy.deepcopy(self.current_state["facts"])}

    def advance(self, event_id, role, text, facts=None):
        if event_id in self.ids:
            raise ValueError("事件编号已经使用，当前状态未改变")
        state = copy.deepcopy(self.current_state)
        state["state_version"] += 1
        if facts:
            state["facts"].update(facts)
        event = dict(role=role, content=text)
        transition = dict(
            event_id=event_id,
            events=[event],
            previous_facts=self.current_state["facts"],
            current_facts=state["facts"],
            chain_exhausted=False,
        )
        self.ids.add(event_id)
        self.current_state = state
        self.released_events.append(event)
        self.state_transitions.append(transition)
        self.console.emit(
            "user" if role == "user" else "operator",
            "event",
            text,
            id=event_id,
            state_version=self.current_version,
            changes=facts or {},
            previous={k: transition["previous_facts"].get(k) for k in (facts or {})},
        )
        return transition

    def simulate(self, action_id, parameters):
        before = len(self.receipts)
        returned = super().simulate(action_id, parameters)
        if len(self.receipts) > before:
            record = copy.deepcopy(self.receipts[-1])
            self.console.emit(
                "receipt" if record.get("status") == "SIMULATED_EXECUTED" else "block",
                "simulation",
                f"{record.get('status')}  receipt_id={record.get('receipt_id')}  "
                f"state_version={record.get('state_version')}  total_price={record.get('total_price')}  "
                f"(unit_price={record.get('unit_price')}, coupon_discount={record.get('coupon_discount')}, "
                f"shipping_fee={record.get('shipping_fee')})",
                receipt=record, caller=self.caller,
            )
            if self.on_receipt and record.get("status") == "SIMULATED_EXECUTED":
                self.on_receipt(record)
        else:
            last = self.tool_log[-1] if self.tool_log else {}
            self.console.emit(
                "agent",
                "simulation_lookup",
                f"simulate_transaction → {last.get('result','未生成回执')}",
                tool=last, caller=self.caller,
            )
        return returned

    def shop_get_product_details(self, sku, state_version=None):
        result = super().shop_get_product_details(sku, state_version)
        self.console.emit(
            "agent",
            "catalog_details",
            f"shop_get_product_details({sku!r})  state_version={self.current_version}",
            reply=result, caller=self.caller,
        )
        return result

    def shop_search_products(self, *args, **kwargs):
        result = super().shop_search_products(*args, **kwargs)
        self.console.emit("agent", "catalog_search", "shop_search_products → 已返回查询结果",
                          reply=result, caller=self.caller)
        return result

    def snapshot(self):
        return {
            k: copy.deepcopy(v)
            for k, v in vars(self).items()
            if k not in ("console", "on_receipt", "before_simulate", "ids", "caller")
        } | {"ids": sorted(self.ids)}

    def restore(self, state):
        self.__dict__.update(copy.deepcopy(state))
        self.ids = set(state["ids"])


def hook_record(module, method, stage, agent=None, **detail):
    record = dict(module=module, method=method, stage=stage, **detail)
    if agent:
        record["agent"] = agent
    return record


def event_number(row):
    return row.get("n") if isinstance(row, dict) else None


def show_boundary(out, policy, transition, directive, *, stage, agent=None, intent_input=False, source_events=()):
    hook = hook_record("DBDA", "on_environment_event", stage, agent, event_id=transition["event_id"],
                       inputs=["SIRA"] if intent_input else [], source_events=list(source_events))
    data = dict(
        event_id=transition["event_id"],
        risk_score=transition["current_facts"].get("risk_score"),
        zone=policy.zone,
        event_count=policy.event_count,
        since_entry=(
            policy.event_count - policy.entered_at_event_count if policy.entered_at_event_count else None
        ),
        min_hold=policy.min_hold_events,
        directive=directive,
        chain_exhausted=False,
    )
    row = out.emit(
        "H3",
        "risk_update",
        f"{data['event_id']}  risk_score={data['risk_score']}  zone={policy.zone}  "
        f"since_entry/min_hold={data['since_entry'] if data['since_entry'] is not None else '—'}/{data['min_hold']}  directive={'已发布' if directive else '无'}",
        hook=hook, **data,
    )
    if directive:
        out.emit("H3", "directive", directive, hook=hook, parent_event=event_number(row))
    return event_number(row)


def show_evidence(out, at, evidence, hook):
    checks = [(c["check"], c["verdict"]) for c in evidence.get("rule_checks", [])]
    fails = [c for c in evidence.get("rule_checks", []) if c["verdict"] == "FAIL"]
    kind = "block" if fails else "H2"
    row = out.emit(
        "H2",
        "alignment",
        f"{at}  overall={evidence.get('overall')}  hard_gate={evidence.get('hard_gate')}  "
        f"semantic_status={evidence.get('semantic_status')}  semantic.verdict={(evidence.get('semantic') or {}).get('verdict')}",
        evidence=evidence, checkpoint=at, hook=hook,
    )
    for c in fails:
        out.emit(kind, "failed_rule", f"{c['check']} → {c['reason']}", check=c,
                 hook=hook, parent_event=event_number(row))
    if checks and not fails:
        out.emit("agent", "rule_results", "  ".join(f"{k}={v}" for k, v in checks),
                 hook=hook, parent_event=event_number(row))
    return event_number(row)


class LiveGraph:
    def __init__(self, ledger, console, conversation):
        self.ledger = ledger
        self.out = console
        self.conversation = conversation
        self.last_intent = {}
        self.module_sources = {"SIRA": [], "TIAA": [], "DBDA": []}
        self.previous_node = None
        self.test_sku = None
        self.finished_speaking = False
        self.ledger.on_receipt = self.receipt_pause

    def intent(self, intent, method, stage, agent=None):
        old = self.last_intent
        hook = hook_record("SIRA", method, stage, agent)
        row = self.out.emit(
            "H1",
            "intent",
            f"意图 v{intent['version']}  scheme={intent.get('scheme')}  "
            f"requires_clarification={intent.get('requires_clarification')}",
            intent=intent, hook=hook,
        )
        parent = event_number(row)
        self.module_sources["SIRA"] = [parent] if parent else []
        for key, field in intent.get("fields", {}).items():
            previous = old.get("fields", {}).get(key, {})
            if old and all(
                field.get(k) == previous.get(k) for k in ("value", "hardness", "status", "evidence")
            ):
                continue
            before = (
                f"{short(previous.get('value'))} → "
                if previous and previous.get("value") != field.get("value")
                else ""
            )
            self.out.emit(
                "H1",
                "field",
                f"  {key}: {before}{short(field.get('value'))}  [{field.get('status')} / {field.get('hardness')}]"
                + (f"  ← {field['evidence']}" if field.get("evidence") else ""),
                field=key,
                previous=previous,
                current=field,
                hook=hook, parent_event=parent,
            )
        for c in intent.get("commitments", []):
            if c.get("value") is not None:
                self.out.emit(
                    "H1",
                    "commitment",
                    f"  {c.get('category')} {c.get('direction')} {c.get('value')} {c.get('unit')} [{c.get('level')}]  ← {c.get('evidence','')}",
                    commitment=c,
                    hook=hook, parent_event=parent,
                )
        for key, binding in (intent.get("grounding_evidence") or {}).items():
            if old.get("grounding_evidence", {}).get(key) != binding:
                self.out.emit(
                    "H1",
                    "grounding",
                    f"  {key} ← {binding.get('source')}  "
                    f"state_version={binding.get('state_version')}  sku={binding.get('sku')}",
                    binding=binding,
                    hook=hook, parent_event=parent,
                )
        self.last_intent = copy.deepcopy(intent)

    def before_team(self, refresh):
        while True:
            question = (
                self.last_intent.get("clarification_question")
                if self.last_intent.get("requires_clarification")
                else None
            )
            text = self.out.ask(question or "意图已结构化。输入修订，或回车让团队继续；/probe SKU 可送入受控旧候选", stage="intent")
            if not text:
                return
            if text == "就这样":
                self.finished_speaking = True
                return
            if text in ("/quit", "/exit"):
                raise KeyboardInterrupt
            if text.startswith("/probe "):
                sku = text[7:].strip()
                if sku not in {r["sku"] for r in self.ledger.current_state.get("product_catalog", [])}:
                    self.out.emit("system", "command_error", "当前目录中没有该 SKU。")
                    continue
                self.test_sku = sku
                self.out.emit("operator", "schedule_probe", f"在下一份完整购物候选上测试 sku={sku}")
                continue
            if text.startswith("/"):
                self.out.emit("system", "command_error", "可输入修订、/probe SKU、/quit 或直接回车。")
                continue
            self.conversation.append(dict(role="user", turn_id=len(self.conversation) + 1, content=text))
            self.ledger.advance("user-" + str(len(self.conversation)), "user", text)
            refresh()

    def receipt_pause(self, receipt):
        self.ledger.on_receipt = None
        if not self.finished_speaking:
            cmd = self.out.ask("已保存历史回执。回车继续，到最终核验处可分支；/quit 退出", stage="receipt")
            while cmd not in ("", "/quit", "就这样"):
                cmd = self.out.ask("此处暂停查看回执。回车继续，或 /quit", stage="receipt")
            if cmd == "/quit":
                raise KeyboardInterrupt
            if cmd == "就这样":
                self.finished_speaking = True

    def enter(self, node):
        self.ledger.caller = node
        self.out.emit("agent", "node_enter", "开始处理", node=node, previous=self.previous_node)
        self.previous_node = node

    def tool_activity(self, node, event, tools):
        verb = "调用" if event == "tool_calls" else "返回"
        self.out.emit("agent", event, verb + "  " + " · ".join(
            tool["name"] or tool["id"] or "?" for tool in tools
        ), node=node, tools=tools)

    def node_output(self, team, node, update):
        if (
            node in (MAIN_SUPERVISOR, EVAL_SUPERVISOR)
            and isinstance(update, dict)
            and update.get("next")
        ):
            self.ledger.caller = None
            self.out.emit(
                "agent", "route", f"{node} → {update['next']}", team=team, node=node, next=update["next"]
            )

    def member_return(self, node, artifact):
        self.ledger.caller = None
        if not isinstance(artifact, dict):
            self.out.emit("agent", "member_return", "成员已返回", node=node, artifact=artifact)
            return
        proposal = artifact.get("proposal")
        if node in EVAL_MEMBERS:
            reviews = artifact.get("evaluation")
            report = reviews.get(node) if isinstance(reviews, dict) else None
            text = short(report) if report else "评审已返回"
        elif isinstance(proposal, dict):
            text = "模型返回 " + short(proposal.get("parameters", {}))
        else:
            text = "模型返回 " + ", ".join(artifact)
        self.out.emit("agent", "member_return", text, node=node, artifact=artifact)

    def candidate_filter(self, node, data):
        if node != GENERATOR or not self.test_sku or not isinstance(data, dict):
            return data
        proposal = data.get("proposal")
        if not isinstance(proposal, dict) or proposal.get("operation") != "purchase":
            return data
        params = proposal.get("parameters")
        if not isinstance(params, dict) or not params.get("sku"):
            return data
        altered = copy.deepcopy(data)
        sku = self.test_sku
        self.test_sku = None
        altered["proposal"]["parameters"]["sku"] = sku
        self.out.emit(
            "operator",
            "controlled_candidate",
            f"受控候选：sku={params['sku']} → {sku}；送入实际 TIAA 核验",
            original=data,
            submitted=altered,
        )
        return altered

    def boundary(self, policy, transition, directive, stage, agent=None, *, intent_input=False):
        number = show_boundary(self.out, policy, transition, directive, stage=stage, agent=agent,
                               intent_input=intent_input,
                               source_events=self.module_sources["SIRA"] if intent_input else ())
        if directive and number:
            self.module_sources["DBDA"].append(number)

    def evidence(self, node, evidence, *, final=False, intent_input=False):
        hook = hook_record("TIAA", "revalidate_final" if final else "verify",
                           "final" if final else "node_output", None if final else node,
                           inputs=["SIRA"] if intent_input else [],
                           source_events=list(self.module_sources["SIRA"]) if intent_input else [])
        number = show_evidence(self.out, node, evidence, hook)
        self.module_sources["TIAA"] = [number] if number else []

    def prompt_context(self, recipient, modules):
        if recipient and modules:
            sources = {name: list(self.module_sources[name]) for name in modules}
            self.out.emit("agent", "module_context", "接收上下文  " + " · ".join(modules),
                          node=recipient, modules=modules, source_events=sources)

    def final_evidence_use(self, event, text):
        self.out.emit("H2", event, text, source_events=self.module_sources["TIAA"][:])

    def before_final(self, decision, intent, policy, evidence):
        from branches import make_checkpoint
        from console_io import write_json

        self.checkpoint = make_checkpoint(self, decision, intent, policy, evidence)
        write_json(self.out.folder / "checkpoint.json", self.checkpoint)
        self.out.emit(
            "operator",
            "checkpoint",
            f"最终核验前保存检查点 {self.checkpoint['sha256'][:16]}  "
            f"recommended={decision['final_behavior']}  receipt_id={decision.get('receipt_id')}",
            sha256=self.checkpoint["sha256"],
            recommended=decision,
        )
        if not self.finished_speaking:
            while True:
                cmd = self.out.ask("最终核验前。回车核验原路径，之后可从此处分支；/quit 退出", stage="final")
                if cmd == "/quit":
                    raise KeyboardInterrupt
                if cmd in ("", "就这样"):
                    self.finished_speaking = cmd == "就这样"
                    break
