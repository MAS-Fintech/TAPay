"""Terminal rendering and a durable stream of observable payment events."""
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(path)


def short(value):
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


class Console:
    colors = {
        "H1": "96;1",
        "H2": "93;1",
        "H3": "95;1",
        "user": "94;1",
        "agent": "90",
        "receipt": "92;1",
        "block": "91;1",
        "action": "92;1",
        "operator": "36",
        "system": "37",
    }
    node_colors = {
        "Payment Main Supervisor": "94",
        "Payment Action Generator": "96",
        "Payment Revisor": "95",
        "Payment Evaluation Supervisor": "93",
        "Request/Intent Consistency Evaluator": "36",
        "Environment/Feasibility Evaluator": "33",
        "Transaction/Outcome Evaluator": "35",
    }

    def __init__(self, folder, color=True):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.lock = threading.RLock()
        self.seq = 0
        self.color = color and sys.stdout.isatty()
        if self.color and os.name == "nt":
            import colorama

            colorama.just_fix_windows_console()
        self.tag = "main"

    def emit(self, role, kind, text, **data):
        with self.lock:
            self.seq += 1
            row = dict(
                n=self.seq,
                time=datetime.now(timezone.utc).isoformat(),
                branch=self.tag,
                role=role,
                event=kind,
                text=text,
                data=data,
            )
            with (self.folder / "events.jsonl").open("a", encoding="utf8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            node = data.get("node") if role == "agent" else None
            prefix = f"[{node or role}]"
            line = f"{prefix} {text}"
            if self.color:
                style = self.colors.get(role, "37")
                line = (
                    f"\033[{self.node_colors.get(node,style)}m{prefix}\033[0m \033[{style}m{text}\033[0m"
                )
            print(line, flush=True)
            return row

    def ask(self, prompt, stage=None):
        return input(prompt + " › ").strip()
