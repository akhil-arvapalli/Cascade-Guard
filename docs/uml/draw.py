"""Draw the design diagrams of the project report: UML, data flow and database.

    python docs/uml/draw.py

Writes PNG files next to this script. Names in the diagrams are the names in the code.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse, Rectangle  # noqa: E402

FILL, EDGE, NOTE = "#FFFBC8", "#A8283A", "#555555"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
Point = tuple[float, float]


class Canvas:
    def __init__(self, height: float = 75) -> None:
        self.fig, self.ax = plt.subplots(figsize=(10, height / 10))
        self.ax.set(xlim=(0, 100), ylim=(0, height))
        self.ax.axis("off")
        self.fig.subplots_adjust(0, 0, 1, 1)

    def text(self, x: float, y: float, s: str, size: float = 11, **kw: object) -> None:
        kw = {"ha": "center", "va": "center", "linespacing": 1.15, **kw}
        if kw.pop("clear", False):  # keep lines from running through the words
            kw["bbox"] = {"fc": "white", "ec": "none", "pad": 0.8}
        self.ax.text(x, y, s, fontsize=size, **kw)

    def box(self, x: float, y: float, w: float, h: float, s: str, size: float = 11) -> None:
        self.ax.add_patch(Rectangle((x, y), w, h, fc=FILL, ec=EDGE, lw=1.4, zorder=2))
        self.text(x + w / 2, y + h / 2, s, size, zorder=3)

    def frame(self, x: float, y: float, w: float, h: float, s: str) -> None:
        self.ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=EDGE, lw=1.4, ls="--"))
        self.text(x + w / 2, y + h - 2.4, s, 12, weight="bold")

    def oval(self, x: float, y: float, s: str, w: float = 25, h: float = 7.5) -> None:
        self.ax.add_patch(Ellipse((x, y), w, h, fc=FILL, ec=EDGE, lw=1.4, zorder=2))
        self.text(x, y, s, 10.5, zorder=3)

    def arrow(
        self,
        a: Point,
        b: Point,
        s: str = "",
        dashed: bool = False,
        up: float = 1.4,
        head: bool = True,
    ) -> None:
        style = {"arrowstyle": "-|>" if head else "-", "color": EDGE, "lw": 1.3}
        self.ax.annotate(
            "",
            b,
            a,
            arrowprops={**style, "ls": "--" if dashed else "-", "shrinkA": 0, "shrinkB": 0},
        )
        if s:
            self.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + up, s, 9.5, color=NOTE, clear=True)

    def actor(self, x: float, y: float, s: str) -> None:
        self.ax.add_patch(Ellipse((x, y + 5), 2.6, 2.6, fc="white", ec=EDGE, lw=1.4))
        for a, b in (((x, y + 3.7), (x, y)), ((x - 2.4, y + 2.4), (x + 2.4, y + 2.4))):
            self.ax.plot(*zip(a, b, strict=True), color=EDGE, lw=1.4)
        for dx in (-2, 2):
            self.ax.plot([x, x + dx], [y, y - 3], color=EDGE, lw=1.4)
        self.text(x, y - 5.6, s, 11, weight="bold")

    def save(self, name: str) -> None:
        self.fig.savefig(Path(__file__).with_name(f"{name}.png"), dpi=200, facecolor="white")
        plt.close(self.fig)


def architecture() -> None:
    c = Canvas(78)
    c.box(3, 66, 27, 9, "AI agent\n(own code or LangChain)")
    c.box(37, 66, 26, 9, "CascadeGuard client\n(sdk/)")
    c.box(70, 66, 27, 9, "Dashboard in the browser\n(React)")
    c.box(22, 51, 56, 8, "Web API: FastAPI (api/)     RunService")
    c.arrow((30, 70.5), (37, 70.5), "steps")
    c.arrow((50, 66), (50, 59), "")
    c.arrow((83, 66), (74, 59), "")
    c.frame(3, 18, 94, 29, "Engine (core/)")
    steps = (
        "1. Grounding\nunsupported part U\nreliance α",
        "2. Second look\nask again if U ≥ 0.2\nown risk H",
        "3. Cascade score\nown + inherited\nrisk",
        "4. Alarm\nabove the\nalarm line?",
        "5. Root cause\nfirst unsupported\nstep",
    )
    for i, s in enumerate(steps):
        c.box(5 + 18.4 * i, 30, 16.4, 11, s, 10)
        if i:
            c.arrow((3 + 18.4 * i, 35.5), (5 + 18.4 * i, 35.5))
    c.arrow((50, 51), (50, 47))
    c.box(5, 20, 34.8, 7, "Entailment model (DeBERTa-v3-large)", 10)
    c.box(41.8, 20, 24, 7, "Language model (Qwen2.5-3B)", 10)
    c.box(68, 20, 27, 7, "Embedding model (bge-small)", 10)
    c.box(3, 4, 27, 8, "Run store\nmemory or PostgreSQL")
    c.box(36.5, 4, 27, 8, "Alarm line\ndata/calibration.json")
    c.box(70, 4, 27, 8, "Alarms\nlog, webhook or Slack")
    for x in (16.5, 50, 83.5):
        c.arrow((x, 18), (x, 12))
    c.save("architecture")


def use_case() -> None:
    c = Canvas(72)
    c.frame(20, 2, 60, 68, "CascadeGuard")
    c.actor(8, 44, "AI agent")
    c.actor(92, 44, "Operator")
    left = (
        (34, 58, "Report a finished step"),
        (34, 46, "Ask before a step"),
        (34, 34, "Finish a run"),
    )
    right = (
        (66, 58, "Watch a run live"), (66, 46, "Receive an alarm"), (66, 34, "Set the alarm line"),
        (66, 22, "Plant a lie (demo)"),
    )  # fmt: skip
    for x, y, s in left:
        c.oval(x, y, s)
        c.arrow((11, 46), (x - 12.5, y), head=False)
    for x, y, s in right:
        c.oval(x, y, s)
        c.arrow((89, 46), (x + 12.5, y), head=False)
    c.oval(34, 18, "Score the step")
    c.oval(34, 8, "Name the faulty step")
    c.arrow((34, 14.2), (34, 11.8), dashed=True)
    c.text(43.5, 13, "«extend» on alarm", 9, color=NOTE)
    c.ax.plot([34, 34], [30.2, 21.8], alpha=0)
    for y in (58, 46):
        c.ax.plot([47.5, 49.5, 49.5], [y, y, 18], color=EDGE, lw=1.2, ls="--")
    c.arrow((49.5, 18), (46.6, 18), dashed=True)
    c.text(49.5, 27, "«include»", 9, color=NOTE, bbox={"fc": "white", "ec": "none", "pad": 1})
    c.save("use_case")


def class_diagram() -> None:
    c = Canvas(80)

    def cls(x: float, y: float, w: float, name: str, fields: str, methods: str) -> None:
        nf, nm = fields.count("\n") + 1, methods.count("\n") + 1
        h1, h2, h3 = 4.2, 1.6 + 2.5 * nf, 1.6 + 2.5 * nm
        total = h1 + h2 + h3
        c.box(x, y - h1, w, h1, "", 10)
        c.text(x + w / 2, y - h1 / 2, name, 11, weight="bold", zorder=3)
        for top, h, s in ((y - h1, h2, fields), (y - h1 - h2, h3, methods)):
            c.ax.add_patch(Rectangle((x, top - h), w, h, fc="white", ec=EDGE, lw=1.2, zorder=2))
            c.text(x + 0.8, top - h / 2, s, 8.8, ha="left", zorder=3, linespacing=1.25)
        assert y - total > 0

    cls(
        1,
        79,
        30,
        "RunService",
        "engine\nrepository\nsessions: dict",
        "start_run(template)\nadd_step(run_id, step)\nfinish_run(run_id)",
    )
    cls(
        36,
        79,
        29,
        "CascadeGuardEngine",
        "embedder, entail_fn\ngenerate_fn\ncalibration",
        "ground(step, preds)\nsecond_look(step)\nanalyze_run(graph)",
    )
    cls(
        70,
        79,
        29,
        "RunSession",
        "graph, scores\ndetector\nalert",
        "add_step(step)\npreview(step)\nresult()",
    )
    cls(1, 50, 22, "Step", "id, kind, output\nretrieved_docs\npredecessors\nprompt", "")
    cls(26, 50, 22, "PipelineGraph", "nodes", "add_step(step)\nedges_into(id)\ndepth(id)")
    cls(51, 50, 22, "StepScore", "H, unsupported\ndisagreement\nalpha, h_cascade", "own\ninherited")
    cls(
        76,
        50,
        23,
        "RunDetector",
        "cal: Calibration\nS",
        "project(value, depth)\nupdate(value, depth)",
    )
    cls(1, 23, 22, "Alert", "run_id\ntriggered_at_step\nroot_causes", "")
    cls(26, 23, 22, "RootCause", "step_id\nshare", "")
    cls(76, 23, 23, "Calibration", "h, statistic\ntarget_far", "advance(s, value, depth)")
    c.arrow((31, 70), (36, 70), "1")
    c.arrow((65, 70), (70, 70), "creates", up=1.6)
    c.arrow((76, 56.6), (46, 50))
    c.arrow((82, 56.6), (68, 50))
    c.arrow((90, 56.6), (90, 50))
    c.arrow((26, 42), (23, 42), "")
    c.arrow((88, 32.6), (88, 23))
    c.arrow((23, 16), (26, 16))
    c.text(50, 2, "Arrows point from a class to the class it uses.", 9.5, color=NOTE)
    c.save("class")


def sequence() -> None:
    c = Canvas(82)
    names = (
        "AI agent",
        "Web API\nRunService",
        "RunSession",
        "Entailment\nmodel",
        "Language\nmodel",
        "Run store",
        "Dashboard",
    )
    xs = [8 + 14 * i for i in range(7)]
    for x, n in zip(xs, names, strict=True):
        c.box(x - 6, 73, 12, 7.5, n, 10.5)
        c.ax.plot([x, x], [73, 4], color=EDGE, lw=1, ls="--", zorder=0)
    a, api, s, nli, llm, db, ui = xs
    y = 69.0

    def msg(p: float, q: float, text: str, back: bool = False) -> None:
        nonlocal y
        c.arrow((p, y), (q, y), dashed=back)
        c.text((p + q) / 2, y + 1.6, text, 9.5, clear=True)
        y -= 5.6

    msg(a, api, "1. finished step")
    msg(api, s, "2. add_step")
    msg(s, nli, "3. is each sentence supported?")
    msg(nli, s, "U and α", True)
    top = y + 3.4
    msg(s, llm, "4. same question, 10 times")
    msg(llm, s, "new answers: do they agree?", True)
    c.ax.add_patch(
        Rectangle((s - 4, y + 2.6), llm - s + 10, top - y - 2.6, fc="none", ec=NOTE, lw=1)
    )
    c.text(llm + 5.6, top - 1.6, "only if U ≥ 0.2", 9, ha="right", color=NOTE)
    c.text(
        s + 1, y + 0.4, "5. own risk H, cascade score,\n    above the alarm line?", 9.5, ha="left"
    )
    y -= 6
    msg(s, api, "score, alarm", True)
    msg(api, db, "6. save scores and alarm")
    msg(api, a, "7. go on, or stop: step 1 was wrong", True)
    msg(ui, api, "8. GET /v1/runs/{id}, about 3 times a second")
    c.save("sequence")


def activity() -> None:
    c = Canvas(96)

    def diamond(x: float, y: float, s: str, w: float = 26, h: float = 9) -> None:
        pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        c.ax.add_patch(plt.Polygon(pts, fc=FILL, ec=EDGE, lw=1.4, zorder=2))
        c.text(x, y, s, 10.5, zorder=3)

    c.ax.add_patch(Ellipse((50, 93), 3, 3, fc=EDGE, ec=EDGE))
    flow = (
        (82, "Receive a finished step"),
        (72, "Compare each sentence with\neverything the step was given"),
    )
    for y, s in flow:
        c.box(34, y - 3.5, 32, 7, s)
    diamond(50, 60.5, "Unsupported ≥ 0.2?")
    c.box(72, 57, 25, 7, "Ask the model again,\n10 times")
    c.box(34, 44.5, 32, 7, "Own risk, then add\ninherited risk")
    diamond(50, 35, "Above the alarm line?")
    c.box(72, 31.5, 25, 7, "Name the faulty step,\nsend the alarm")
    c.box(34, 19, 32, 7, "Save scores, answer the agent")
    diamond(50, 10, "More steps?", 22, 8)
    c.ax.add_patch(Ellipse((82, 10), 3.6, 3.6, fc="white", ec=EDGE, lw=1.4))
    c.ax.add_patch(Ellipse((82, 10), 2.2, 2.2, fc=EDGE, ec=EDGE))
    for a, b, s, dx in (
        (91.5, 85.5, "", 0), (78.5, 75.5, "", 0), (68.5, 65, "", 0), (56, 51.5, "no", 2.5),
        (44.5, 39.5, "", 0), (30.5, 26, "no", 2.5), (19, 14, "", 0),
    ):  # fmt: skip
        c.arrow((50, a), (50, b))
        c.text(50 + dx, (a + b) / 2, s, 9.5, color=NOTE)
    c.arrow((63, 60.5), (72, 60.5), "yes")
    c.ax.plot([84.5, 84.5], [57, 48], color=EDGE, lw=1.3)
    c.arrow((84.5, 48), (66, 48))
    c.arrow((63, 35), (72, 35), "yes")
    c.ax.plot([84.5, 84.5], [31.5, 22.5], color=EDGE, lw=1.3)
    c.arrow((84.5, 22.5), (66, 22.5))
    c.arrow((61, 10), (80.2, 10), "no")
    c.ax.plot([39, 18, 18], [10, 10, 82], color=EDGE, lw=1.3)
    c.arrow((18, 82), (34, 82))
    c.text(28, 11.4, "yes", 9.5, color=NOTE)
    c.save("activity")


def deployment() -> None:
    c = Canvas(66)
    c.frame(2, 36, 30, 27, "Agent's machine")
    c.box(5, 49, 24, 7, "AI agent")
    c.box(5, 39, 24, 7, "CascadeGuard client")
    c.frame(38, 15, 60, 48, "Server with an NVIDIA GPU (4 GB)")
    c.box(41, 46, 25, 10, "FastAPI server\nand engine")
    c.box(70, 46, 25, 10, "Three models\non the GPU")
    c.box(41, 31, 25, 8, "Dashboard files")
    c.box(70, 31, 25, 8, "Alarm line\ncalibration.json")
    c.box(41, 18, 54, 8, "Optional: queue worker (python -m api.worker)")
    c.box(2, 18, 30, 9, "Browser")
    c.box(2, 3, 30, 8, "Slack or webhook (optional)")
    c.box(38, 3, 28, 8, "PostgreSQL (optional)")
    c.box(70, 3, 28, 8, "Redis (optional)")
    c.arrow((17, 49), (17, 46))
    c.arrow((29, 42.5), (41, 50), "HTTP", up=0)
    c.arrow((66, 51), (70, 51))
    c.arrow((32, 23), (41, 34), "HTTP", up=0)
    c.arrow((52, 15), (52, 11))
    c.arrow((84, 15), (84, 11))
    c.arrow((40, 15), (30, 11), "alarms", up=1.6)
    c.save("deployment")


def process(c: Canvas, x: float, y: float, s: str, r: float = 8.5) -> None:
    """A data flow process: a numbered circle."""
    c.ax.add_patch(Ellipse((x, y), 2 * r, 2 * r, fc=FILL, ec=EDGE, lw=1.4, zorder=2))
    c.text(x, y, s, 10, zorder=3)


def store(c: Canvas, x: float, y: float, w: float, name: str) -> None:
    """A data store: open on the right, with its number in a small box."""
    h = 4.6
    c.ax.add_patch(Rectangle((x, y - h / 2), w, h, fc=FILL, ec="none", zorder=1))
    for yy in (y - h / 2, y + h / 2):
        c.ax.plot([x, x + w], [yy, yy], color=EDGE, lw=1.4, zorder=2)
    c.ax.plot([x, x], [y - h / 2, y + h / 2], color=EDGE, lw=1.4, zorder=2)
    c.ax.plot([x + 4.5, x + 4.5], [y - h / 2, y + h / 2], color=EDGE, lw=1.4, zorder=2)
    num, label = name.split(" ", 1)
    c.text(x + 2.25, y, num, 10, zorder=3)
    c.text(x + 4.5 + (w - 4.5) / 2, y, label, 10, zorder=3)


def dfd_context() -> None:
    c = Canvas(48)
    process(c, 50, 24, "0\nCascadeGuard", 11)
    c.box(2, 17, 20, 14, "AI agent")
    c.box(78, 28, 20, 14, "Operator\n(browser)")
    c.box(78, 2, 20, 12, "Slack or webhook")
    c.arrow((22, 27), (39.4, 27), "finished steps")
    c.arrow((39.4, 21), (22, 21), "score, go or stop", up=-1.6)
    c.arrow((78, 38), (58.5, 31), "good runs, false-alarm target", up=2.2)
    c.arrow((60.5, 27), (78, 32), "live view, alarms, results", up=-2.6)
    c.arrow((59, 17.5), (78, 9), "alarm with the faulty step", up=-2.4)
    c.save("dfd_context")


def dfd_level1() -> None:
    c = Canvas(80)
    c.box(2, 33, 16, 14, "AI agent")
    c.box(40, 2, 16, 12, "Operator\n(browser)")
    c.box(90, 47, 9, 10, "Slack or\nwebhook", 9.5)
    process(c, 30, 66, "1.0\nReceive\nthe step", 8)
    process(c, 55, 66, "2.0\nScore own risk\n(entailment,\nsecond look)", 8)
    process(c, 80, 66, "3.0\nAdd inherited\nrisk", 8)
    process(c, 80, 40, "4.0\nCheck alarm\nline, name\nthe origin", 8)
    process(c, 22, 8, "5.0\nShow runs", 6.5)
    process(c, 80, 7, "6.0\nSet alarm\nline", 6.5)
    store(c, 30, 22, 24, "D1 Run store")
    store(c, 71, 22, 18, "D2 Alarm line")
    c.arrow((18, 45), (26, 59.1), "finished step", up=0)
    c.arrow((38, 66), (47, 66), "step and\nits inputs", up=4.2)
    c.arrow((63, 66), (72, 66), "H and α", up=1.6)
    c.arrow((80, 58), (80, 48))
    c.text(73.5, 53, "cascade\nscore", 9.5, color=NOTE)
    c.arrow((72, 40), (18, 40), "score, go or stop")
    c.arrow((73.2, 35.9), (54, 24.3), "scores, alarm", up=1.8)
    c.arrow((80, 24.3), (80, 32))
    c.text(85.5, 28, "alarm line", 9.5, color=NOTE)
    c.arrow((85.4, 45.9), (90, 50))
    c.text(91.5, 44, "alarm", 9.5, color=NOTE)
    c.arrow((36, 19.7), (26.8, 12.4), "runs, scores", up=0)
    c.arrow((28.5, 8), (40, 8), "live view", up=1.6)
    c.arrow((56, 7), (73.5, 7), "good runs", up=-2.2)
    c.arrow((52, 19.7), (74.2, 10.1), "their scores", up=1.6)
    c.arrow((80, 13.5), (80, 19.7))
    c.save("dfd_level1")


def er() -> None:
    c = Canvas(66)

    def entity(x: float, top: float, w: float, name: str, rows: list[str]) -> tuple[float, float]:
        h1, h2 = 4.6, 1.6 + 2.6 * len(rows)
        c.box(x, top - h1, w, h1, "")
        c.text(x + w / 2, top - h1 / 2, name, 11.5, weight="bold", zorder=3)
        c.ax.add_patch(Rectangle((x, top - h1 - h2), w, h2, fc="white", ec=EDGE, lw=1.2, zorder=2))
        for i, row in enumerate(rows):
            c.text(x + 0.9, top - h1 - 2.1 - 2.6 * i, row, 9.3, ha="left", zorder=3)
        return top - h1, top - h1 - h2

    def link(a: Point, b: Point, ma: str, mb: str, s: str, up: float = 1.4) -> None:
        c.ax.plot(*zip(a, b, strict=True), color=EDGE, lw=1.3, zorder=1)
        for p, q, m in ((a, b, ma), (b, a, mb)):
            dx, dy = q[0] - p[0], q[1] - p[1]
            n = (dx * dx + dy * dy) ** 0.5
            x = p[0] + 2.6 * dx / n + (1.3 if dy else 0)
            y = p[1] + 2.6 * dy / n + (0 if dy else 1.3)
            c.text(x, y, m, 10.5, weight="bold", color=EDGE)
        c.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + up, s, 9.5, color=NOTE, clear=True)

    entity(2, 63, 27, "pipeline_runs", [
        "PK  run_id: UUID",
        "pipeline_template_id: text",
        "started_at, completed_at",
        "status: running | completed",
        "            | alerted",
    ])  # fmt: skip
    entity(37, 63, 27, "steps", [
        "PK, FK  run_id: UUID",
        "PK  step_id: text",
        "kind, output: text",
        "retrieved_doc_ids: text[]",
        "tool_call: JSON",
        "h_score, h_cascade: float",
        "chaf, chrs: float",
        "semantic_entropy: float",
        "monitored_fidelity: text",
        "created_at: time",
    ])  # fmt: skip
    entity(72, 63, 26, "step_edges", [
        "PK, FK  run_id: UUID",
        "PK, FK  from_step: text",
        "PK, FK  to_step: text",
        "alpha: float",
        "alpha_method: nli | cosine",
        "            | attention",
    ])  # fmt: skip
    entity(2, 28, 27, "alerts", [
        "PK  alert_id: UUID",
        "FK  run_id: UUID",
        "triggered_at_step: text",
        "s_n_value: float",
        "root_cause_step: text",
        "created_at: time",
    ])  # fmt: skip
    link((29, 52), (37, 52), "1", "N", "has", up=2.6)
    link((15.5, 41.8), (15.5, 28), "1", "N", "raises", up=0)
    link((64, 50), (72, 50), "1", "N", "from", up=2.6)
    link((64, 42), (72, 42), "1", "N", "to", up=2.6)
    c.text(
        68, 14,
        "PK: primary key    FK: foreign key\n"
        "1 to N: one row on the left belongs to many on the right\n"
        "Deleting a run deletes its steps, edges and alarms (ON DELETE CASCADE).",
        9.8, color=NOTE,
    )  # fmt: skip
    c.save("er")


if __name__ == "__main__":
    for draw in (
        architecture, use_case, class_diagram, sequence, activity, deployment,
        dfd_context, dfd_level1, er,
    ):  # fmt: skip
        draw()
