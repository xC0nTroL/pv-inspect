"""World 5 – a small forward-chaining inference engine (a production system).

The classic architecture of a rule-based expert system, in three parts:

* **Working memory** – the facts known about the current case (here: one image). A fact has a kind
  ("detection", "finding", "pattern", "verdict") and attributes. Facts can be added and retracted.
* **Rule base** – IF-THEN rules. A rule's condition looks at working memory and returns every combination
  of facts it applies to (a *binding*); its action changes working memory for one binding.
* **Inference engine** – the recognise-act cycle:
    1. match: collect every (rule, binding) whose condition holds – the *agenda*;
    2. conflict resolution: pick the activation with the highest salience (ties: rule order);
    3. act: fire it, then repeat until the agenda is empty.
  *Refraction*: an activation fires at most once, so the cycle always ends. Activations whose facts
  have been retracted are dropped.

Every fact remembers the rule and the premise facts that produced it, so the engine can answer
**why** a conclusion was reached (`explain`). The trace lists every firing in order (**how**).

The engine knows nothing about solar panels: all domain knowledge is in the rules and the knowledge base.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass(eq=False)
class Fact:
    id: int
    kind: str
    attrs: dict
    rule: str | None = None             # rule that asserted it (None = input fact)
    premises: tuple["Fact", ...] = ()   # facts that rule matched
    retracted_by: str | None = None

    def __getitem__(self, key):
        return self.attrs[key]

    def __setitem__(self, key, value):
        self.attrs[key] = value

    def get(self, key, default=None):
        return self.attrs.get(key, default)

    @property
    def alive(self) -> bool:
        return self.retracted_by is None

    def __repr__(self) -> str:
        keys = ("cls", "name", "score", "status", "severity", "priority")
        shown = ", ".join(f"{k}={self.attrs[k]:.2f}" if isinstance(self.attrs[k], float) else f"{k}={self.attrs[k]}"
                          for k in keys if k in self.attrs)
        return f"{self.kind}#{self.id}({shown})"


class WorkingMemory:
    def __init__(self):
        self.facts: list[Fact] = []

    def add(self, kind: str, rule: str | None = None, premises: Iterable[Fact] = (), **attrs) -> Fact:
        fact = Fact(len(self.facts), kind, attrs, rule, tuple(premises))
        self.facts.append(fact)
        return fact

    def retract(self, fact: Fact, rule: str) -> None:
        fact.retracted_by = rule

    def query(self, kind: str, **equal) -> list[Fact]:
        """Live facts of one kind whose attributes equal the given values."""
        return [f for f in self.facts if f.alive and f.kind == kind
                and all(f.attrs.get(k) == v for k, v in equal.items())]


@dataclass
class Rule:
    name: str
    description: str
    salience: int
    condition: Callable[[WorkingMemory], Iterable[tuple[Fact, ...]]]
    action: Callable[..., str | None]   # action(wm, *binding) -> short text for the trace


@dataclass
class Firing:
    cycle: int
    rule: str
    binding: tuple[Fact, ...]
    effect: str


@dataclass
class Engine:
    rules: list[Rule]
    max_cycles: int = 10_000
    trace: list[Firing] = field(default_factory=list)

    def run(self, wm: WorkingMemory) -> WorkingMemory:
        fired: set[tuple] = set()
        order = {r.name: i for i, r in enumerate(self.rules)}
        for cycle in range(self.max_cycles):
            agenda = [(rule, binding) for rule in self.rules for binding in rule.condition(wm)
                      if (rule.name, tuple(f.id for f in binding)) not in fired
                      and all(f.alive for f in binding)]
            if not agenda:
                return wm
            rule, binding = min(agenda, key=lambda a: (-a[0].salience, order[a[0].name]))
            fired.add((rule.name, tuple(f.id for f in binding)))
            effect = rule.action(wm, *binding) or ""
            self.trace.append(Firing(cycle, rule.name, binding, effect))
        raise RuntimeError("inference did not converge")


def explain(fact: Fact, depth: int = 0) -> list[str]:
    """Why-explanation: the chain of rules and premises that led to a fact."""
    pad = "  " * depth
    if fact.rule is None:
        lines = [f"{pad}- {fact!r} (input)"]
    else:
        lines = [f"{pad}- {fact!r} <= rule {fact.rule}"]
        for p in fact.premises:
            lines += explain(p, depth + 1)
    if fact.retracted_by:
        lines[0] += f"  [retracted by {fact.retracted_by}]"
    return lines
