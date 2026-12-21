"""The host-side reason context: the plan list and the memory store.

Design: docs/robodojo_reason_sft_v1.md S2.3 / S3.2.

The reason design has the model EDIT a context rather than restate it.  Plan and
Memory are gated lines -- absent on the overwhelming majority of steps -- so the
thing that persists between decodes has to live somewhere, and that somewhere is
here.  Every step renders this object into the prefix; a Plan or Memory line in
the output is an edit applied back to it.

Two properties are load-bearing and are what the tests pin:

* **A Plan line is AUTHORITATIVE, a Memory line is a MERGE.**  The model emits
  the whole plan list when it re-plans, so a plan edit replaces; it emits only
  the slots it can answer, so a memory edit merges.  Getting this backwards
  makes memory silently lossy (each write erasing the last) while every shape
  check still passes.
* **Rendering is a pure function of the context.**  Training feeds a stored
  snapshot and inference feeds a live object; if render() depended on anything
  else, those two would diverge and the model would meet a prefix at deployment
  that it never saw in training -- the same class of bug as the mask mismatch
  in S13.2.

Disabled (`enabled=False`) the object still exists but renders to the empty
string and ignores edits, which is exactly the pre-context behaviour.  That is
the switch the config exposes, and it is what makes the with/without ablation a
one-line change rather than two code paths.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# An item the model declared but cannot expand yet (S5.3): it knows the step
# exists, and knows it lacks the information to say what it is.
UNEXPANDED = "?"

STATE_TODO = "todo"
STATE_DOING = "doing"
STATE_DONE = "done"
STATE_UNEXPANDED = "unexpanded"


@dataclass
class PlanItem:
    text: str
    state: str = STATE_TODO
    blocked_on: List[str] = field(default_factory=list)

    def render(self, index: int) -> str:
        mark = {STATE_DONE: "[x]", STATE_DOING: "[>]", STATE_UNEXPANDED: "[?]"}.get(
            self.state, "[ ]"
        )
        return f"{index} {mark} {self.text}"


@dataclass
class ReasonContext:
    """Plan list + memory store, rendered into the prefix every step."""

    enabled: bool = False
    plan: List[PlanItem] = field(default_factory=list)
    memory: Dict[str, str] = field(default_factory=dict)
    pointer: int = 1

    # -- edits ---------------------------------------------------------------
    def set_plan(self, text: str) -> None:
        """Replace the whole list.  A Plan line is the model's full restatement.

        Parsed from the same serialisation `render` emits, so a decoded line can
        be fed straight back in.  Items are `<n> <text>`; `?` marks unexpanded.
        """
        if not self.enabled or not text:
            return
        items: List[PlanItem] = []
        for chunk in text.split(";"):
            chunk = chunk.strip()
            if not chunk:
                continue
            body = chunk.split(" ", 1)[1].strip() if " " in chunk else chunk
            for mark, state in (("[x]", STATE_DONE), ("[>]", STATE_DOING),
                                ("[?]", STATE_UNEXPANDED), ("[ ]", STATE_TODO)):
                if body.startswith(mark):
                    body = body[len(mark):].strip()
                    break
            else:
                state = STATE_TODO
            if body == UNEXPANDED:
                state = STATE_UNEXPANDED
            items.append(PlanItem(text=body, state=state))
        self.plan = items

    def update_memory(self, text: str) -> None:
        """Merge `key: value` pairs.  NEVER replaces the store.

        The model writes a slot when it becomes answerable, so a Memory line
        carries what it can answer NOW, not the whole store.  Replacing here
        would drop every earlier slot the moment a new one is written -- and
        nothing downstream would notice, because the store would still be
        well-formed and the loss would still fall.
        """
        if not self.enabled or not text:
            return
        for chunk in text.split(";"):
            chunk = chunk.strip()
            if not chunk or ":" not in chunk:
                continue
            key, _, value = chunk.partition(":")
            self.memory[key.strip()] = value.strip()

    def set_pointer(self, value) -> None:
        if not self.enabled:
            return
        try:
            self.pointer = max(1, int(str(value).strip()))
        except (TypeError, ValueError):
            return
        for i, item in enumerate(self.plan, start=1):
            if item.state == STATE_UNEXPANDED:
                continue
            item.state = (
                STATE_DONE if i < self.pointer
                else STATE_DOING if i == self.pointer
                else STATE_TODO
            )

    def apply(self, fields: Dict[str, str]) -> "ReasonContext":
        """Apply one step's reason output.  Order matters.

        Plan first: a re-plan can change how many items exist, so a pointer
        applied before it would mark states on a list that is about to be
        thrown away.
        """
        if not self.enabled:
            return self
        self.set_plan(fields.get("plan", ""))
        self.update_memory(fields.get("memory", ""))
        if fields.get("pointer"):
            self.set_pointer(fields["pointer"])
        return self

    # -- rendering -----------------------------------------------------------
    def render(self) -> str:
        """The prefix text.  Empty when disabled OR when nothing is known yet.

        An empty context renders to "" rather than to a header with nothing
        under it: a constant string carries no information and would just spend
        prefix tokens on every step of every episode.
        """
        if not self.enabled:
            return ""
        parts: List[str] = []
        if self.plan:
            parts.append("Plan:\n" + "\n".join(
                item.render(i) for i, item in enumerate(self.plan, start=1)
            ))
        if self.memory:
            parts.append("Memory:\n" + "\n".join(
                f"{k}: {v}" for k, v in sorted(self.memory.items())
            ))
        return "\n".join(parts)

    # -- snapshots (training reads these; inference produces them) -----------
    def snapshot(self) -> dict:
        return {
            "plan": [{"text": i.text, "state": i.state} for i in self.plan],
            "memory": dict(self.memory),
            "pointer": self.pointer,
        }

    @classmethod
    def from_snapshot(cls, snap: Optional[dict], *, enabled: bool = True) -> "ReasonContext":
        ctx = cls(enabled=enabled)
        if not snap:
            return ctx
        ctx.plan = [
            PlanItem(text=str(i.get("text", "")), state=str(i.get("state", STATE_TODO)))
            for i in (snap.get("plan") or [])
        ]
        ctx.memory = {str(k): str(v) for k, v in (snap.get("memory") or {}).items()}
        try:
            ctx.pointer = int(snap.get("pointer", 1))
        except (TypeError, ValueError):
            ctx.pointer = 1
        return ctx

    def reset(self) -> None:
        self.plan = []
        self.memory = {}
        self.pointer = 1
