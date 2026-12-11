"""vm/control.py: extra runs after the main chain, only if there is time for them (amendments 6 and 7).

    python3 vm/control.py runs/chain/control_plan.json

Waits until every step of the main chain is done. Then it looks at the clock. The plan names the latest moment
the extra run may end, which keeps the session inside its budget, and the fewest minutes worth starting for.
With enough time left it runs its own steps, otherwise it records why it was skipped. A step can ask for its own
`needs_minutes` and is left out, with a note, when fewer are left. `{seconds}` in a command becomes the time left
when that step starts. The main chain's record and results are only read. The control's own record is
runs/chain/control.json. Standard library only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from chain import ROOT, Chain  # noqa: E402


class Control(Chain):
    def __init__(self, plan: dict, root: Path = ROOT, **kw):
        super().__init__(plan, root, **kw)
        self.main_path, self.path = self.path, root / "runs" / "chain" / "control.json"
        self.state = {"steps": {}}

    def seconds_left(self) -> float:
        return self.plan["latest_end"] - time.time()

    def run(self, step: dict) -> None:
        left = self.seconds_left() / 60
        if left < step.get("needs_minutes", 0):
            self.state.setdefault("left_out", {})[step["name"]] = f"{left:.0f} minutes left, {step['needs_minutes']:g} needed"
            return
        super().run(step | {"command": step["command"].replace("{seconds}", str(max(1, int(self.seconds_left()))))})

    def wait_for_main(self) -> str:
        """How the main chain ended: "done" or "failed"."""
        while True:
            st = json.loads(self.main_path.read_text(encoding="utf-8")) if self.main_path.exists() else {}
            if st.get("status") in ("done", "failed"):
                return st["status"]
            time.sleep(self.poll_s)

    def go(self) -> str:
        self.save(status="waiting", step="", why="")
        if self.wait_for_main() != "done":
            self.save(status="skipped", why="the main run did not finish")
            return "skipped"
        left, least = self.seconds_left() / 60, self.plan["least_minutes"]
        if left < least:
            self.save(status="skipped", why=f"{left:.0f} minutes left, {least:g} needed")
            return "skipped"
        self.save(minutes_at_start=round(left, 1))
        return self.execute()


if __name__ == "__main__":
    print(Control(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))).go(), flush=True)
