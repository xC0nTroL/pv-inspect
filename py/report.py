"""World 6 – turn the expert system's working memory into the JSON report the application shows.

Shared by the local analysis service (backend/main.py, CPython) and the in-browser engine (pwa/engine.js, Pyodide),
so both produce exactly the same report.
"""
from __future__ import annotations

from expert_system import build_rules, diagnose, explain


def _finding(f, kb: dict) -> dict:
    return dict(id=f.id, cls=f["cls"], code=kb["defects"][f["cls"]]["code"], status=f["status"],
                score=round(float(f["score"]), 4), box=[round(float(v), 5) for v in f["box"]], level=f["level"],
                severity=f["severity"], severity_name=kb["severity_levels"][f["severity"]]["name"],
                impact=f["impact"], effect=f["effect"], causes=f["causes"], action=f["action"],
                parts=f["parts"], flags=f["flags"], alternative=f["alternative"], why=explain(f))


def build_report(boxes, scores, labels, kb: dict) -> dict:
    """Run the expert system on the fused detections and return the report."""
    rep = diagnose(boxes, scores, labels, kb=kb)
    return dict(
        verdict=rep["verdict"],
        findings=[_finding(f, kb) for f in rep["findings"]],
        patterns=[dict(name=p["name"], severity=p["severity"], action=p["action"], flags=p.get("flags", []),
                       why=explain(p)) for p in rep["patterns"]],
        absorbed=[dict(cls=f["cls"], score=round(float(f["score"]), 4), box=[round(float(v), 5) for v in f["box"]],
                       status=f["status"], reason=f.retracted_by) for f in rep["absorbed"]],
        trace=[dict(cycle=t.cycle, rule=t.rule, effect=t.effect) for t in rep["trace"] if t.rule != "R1"],
        rejected_detections=sum(t.rule == "R1" for t in rep["trace"]),
        raw_detections=len(scores),
        explanation=explain(rep["verdict_fact"]),
    )


def knowledge(kb: dict) -> dict:
    """The knowledge base and the rule base, for the Knowledge tab."""
    return dict(
        version=kb["version"], parameters=kb["parameters"], levels=kb["levels"],
        severity_levels={int(k): v for k, v in kb["severity_levels"].items()},
        defects=[dict(cls=c, **d) for c, d in kb["defects"].items()],
        rules=[dict(name=r.name, salience=r.salience, description=r.description) for r in build_rules(kb)],
    )
