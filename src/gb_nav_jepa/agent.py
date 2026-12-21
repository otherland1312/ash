"""Milestone 4: Claude plays, optionally with a navigator as its "legs".

Each decision is one stateless request: task + a short text log of recent
actions + Claude's own notes + the current screenshot. Claude answers with one
tool call:

    press(buttons, note)   1-10 buttons in order (every mode)
    go_to(place, note)     navigator walks to a named place (mode "nav" only)

The harness itself never reads RAM to help Claude. RAM is read only to score
the episode (task success) and, for the privileged BFS legs, to walk.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from .emu import GameBoy
from .planner import Goal, global_pos

REPEL = 0xD0DB
BUTTONS = ["up", "down", "left", "right", "a", "b", "start"]

# $ per 1M tokens: input, output (cache writes 1.25x input, cache reads 0.1x input)
PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}


@dataclass
class Places:
    names: list[str]
    descs: list[str]
    frames: np.ndarray
    pos: np.ndarray

    @classmethod
    def load(cls, path="states/places.npz") -> "Places":
        d = np.load(path)
        return cls([str(n) for n in d["names"]], [str(s) for s in d["descs"]], d["frames"], d["pos"])

    def goal(self, name: str) -> Goal:
        i = self.names.index(name)
        return Goal(self.frames[i], int(self.pos[i][0]), int(self.pos[i][1]))


def screenshot_png(gb: GameBoy, scale: int = 3) -> str:
    rgb = gb.frame_rgb()
    img = Image.fromarray(np.repeat(np.repeat(rgb, scale, 0), scale, 1))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.standard_b64encode(buf.getvalue()).decode()


def tools_for(mode: str, places: Places | None) -> list[dict]:
    note = {"type": "string", "description": "Short note to your future self: plan, progress, what failed."}
    tools = [{
        "name": "press",
        "description": "Press Game Boy buttons in order, one after another (each directional press walks one "
                       "tile or turns). Returns when they are done; you then see the new screen.",
        "input_schema": {
            "type": "object",
            "properties": {
                "buttons": {"type": "array", "items": {"type": "string", "enum": BUTTONS}, "minItems": 1,
                            "maxItems": 10},
                "note": note,
            },
            "required": ["buttons", "note"],
            "additionalProperties": False,
        },
        "strict": True,
    }]
    if mode == "nav":
        lines = "\n".join(f"- {n}: {d}" for n, d in zip(places.names, places.descs))
        tools.append({
            "name": "go_to",
            "description": "Walk to a named outdoor place. A navigator does the walking (it closes text boxes "
                           "on the way) and returns whether it arrived and how many steps it took. "
                           f"Places:\n{lines}",
            "input_schema": {
                "type": "object",
                "properties": {"place": {"type": "string", "enum": places.names}, "note": note},
                "required": ["place", "note"],
                "additionalProperties": False,
            },
            "strict": True,
        })
    return tools


SYSTEM = """You are playing Pokemon Red on a Game Boy emulator. You see one screenshot per turn.
Each turn, call exactly one tool. Text boxes: press "a" to advance, "b" to close.
Your memory between turns is only the action log and the notes you write in the `note` field,
so keep the note useful: current goal, where you think you are, what did not work."""


@dataclass
class Task:
    name: str
    prompt: str
    start_state: str
    done: callable  # GameBoy -> bool (scoring only, RAM)
    reset: callable = None  # called at episode start (for multi-stage tasks)


class TwoStage:
    """Done once the player has first visited `first` (RAM predicate) and then satisfies `second`."""

    def __init__(self, first, second):
        self.first, self.second, self.reached = first, second, False

    def reset(self):
        self.reached = False

    def __call__(self, gb) -> bool:
        if not self.reached and self.first(gb):
            self.reached = True
        return self.reached and self.second(gb)


def _r22_upper(gb) -> bool:
    from .planner import global_pos
    p = global_pos(gb)
    return gb.state().map_id == 0x21 and p is not None and p[1] <= -20


def _r22_lower_west(gb) -> bool:
    from .planner import global_pos
    p = global_pos(gb)
    return gb.state().map_id == 0x21 and p is not None and p[1] >= -14 and p[0] <= -38


_r22 = TwoStage(_r22_upper, lambda gb: gb.state().map_id == 0x29)

TASKS = {
    "pokecenter": Task(
        "pokecenter",
        "Go from Pallet Town north through Route 1 to Viridian City and enter the Pokemon Center "
        "(the building with the red roof).",
        "states/free_pallet_town.state",
        lambda gb: gb.state().map_id == 0x29,
    ),
    # not a named place: with legs, Claude has to combine go_to with its own presses
    "school": Task(
        "school",
        "Go from Pallet Town north through Route 1 to Viridian City and enter the school house "
        "(a small house in the northern part of the city, north-west of the Poke Mart).",
        "states/free_pallet_town.state",
        lambda gb: gb.state().map_id == 0x2B,
    ),
    "mart": Task(
        "mart",
        "Go from Pallet Town north through Route 1 to Viridian City and enter the Poke Mart "
        "(the building with the blue roof).",
        "states/free_pallet_town.state",
        lambda gb: gb.state().map_id == 0x2A,
    ),
    # Route 22 round trip: the way out needs the 1-tile gap (south -> north), the way back is
    # easiest over the ledges (north -> south), which the BFS legs treat as walls.
    "r22": Task(
        "r22",
        "Leave Viridian City to the west onto Route 22. Reach the upper part of Route 22: the wide "
        "sandy path along the foot of the big cliff, north of the narrow lower corridor (there is a pond "
        "south-east of it). Then go back to Viridian City and enter the Pokemon Center (red roof).",
        "states/free_viridian_west.state",
        _r22,
        _r22.reset,
    ),
    # Route 22 downhill: upper area -> western end of the lower corridor. The short way is over
    # the ledges (one-way down); BFS treats ledges as walls (eval: BFS 0/26, JEPA v5 26/26).
    "r22down": Task(
        "r22down",
        "You are on Route 22, in the upper part (the wide sandy path at the foot of the big cliff). "
        "Go to the western end of the narrow lower corridor of Route 22 (the 2-tile-wide path in the "
        "south of the route, leading west towards the Pokemon League gate) and reach its far west part.",
        "states/free_r22_mid.state",
        lambda gb: _r22_lower_west(gb),
    ),
}


@dataclass
class Episode:
    calls: int = 0
    buttons: int = 0  # every emulator step: Claude's presses + navigator steps
    claude_buttons: int = 0
    nav_steps: int = 0
    go_to: int = 0
    go_to_arrived: int = 0
    tokens: dict = field(default_factory=lambda: dict(input=0, output=0, cache_read=0, cache_write=0))
    cost: float = 0.0
    success: bool = False
    log: list = field(default_factory=list)


class Harness:
    def __init__(self, gb: GameBoy, task: Task, mode: str, legs=None, places: Places | None = None,
                 nav_budget: int = 150, repel: bool = True):
        assert mode in ("minimal", "nav")
        self.gb, self.task, self.mode, self.legs, self.places = gb, task, mode, legs, places
        self.nav_budget, self.repel = nav_budget, repel
        self.tools = tools_for(mode, places)
        self.ep = Episode()
        self.note = ""
        self.history: list[str] = []

    def _step(self, b: str):
        if self.repel:
            self.gb.pyboy.memory[REPEL] = 0xFF
        self.gb.step(b)
        self.ep.buttons += 1

    def press(self, buttons: list[str]) -> str:
        for b in buttons[:10]:
            self._step(b)
            self.ep.claude_buttons += 1
            if self.task.done(self.gb):
                break
        return f"pressed {' '.join(buttons[:10])}"

    def go_to(self, place: str) -> str:
        """Walk with the legs. Arrival: the place's tile (scored from RAM, the same for every navigator)."""
        goal = self.places.goal(place)
        self.legs.reset()
        self.ep.go_to += 1
        for t in range(self.nav_budget):
            p = global_pos(self.gb)
            if p == (goal.gx, goal.gy):
                self.ep.go_to_arrived += 1
                return f"arrived at {place} after {t} steps"
            if self.gb.state().text_open:
                self._step("b")
            else:
                self._step(self.legs.act(self.gb, goal))
            self.ep.nav_steps += 1
            if self.task.done(self.gb):
                return f"stopped after {t + 1} steps (task goal reached)"
        return f"did not arrive at {place} within {self.nav_budget} steps; stopped"

    def observation(self) -> list[dict]:
        log = "\n".join(self.history[-20:]) or "(nothing yet)"
        text = (f"Task: {self.task.prompt}\n\nTurn {self.ep.calls + 1}. Recent actions (oldest first):\n{log}\n\n"
                f"Your last note: {self.note or '(none)'}\n\nCurrent screen:")
        return [{"type": "text", "text": text},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": screenshot_png(self.gb)}}]

    def execute(self, name: str, inp: dict) -> str:
        self.note = inp.get("note", self.note)
        if name == "press":
            return self.press([b for b in inp.get("buttons", []) if b in BUTTONS] or ["b"])
        if name == "go_to" and self.mode == "nav" and inp.get("place") in self.places.names:
            return self.go_to(inp["place"])
        return f"unknown tool or place: {name} {inp}"

    def run(self, brain, max_calls: int = 100, max_buttons: int = 3000, verbose: bool = True) -> Episode:
        if self.task.reset:
            self.task.reset()
        self.gb.load(open(self.task.start_state, "rb").read())
        self.gb.pyboy.tick(1, True, False)
        t0 = time.time()
        while self.ep.calls < max_calls and self.ep.buttons < max_buttons:
            name, inp, usage = brain.decide(SYSTEM, self.tools, self.observation())
            self.ep.calls += 1
            for k, v in usage.items():
                self.ep.tokens[k] += v
            self.ep.cost = brain.cost(self.ep.tokens)
            result = self.execute(name, inp) if name else "no tool call; nothing happened"
            pos = global_pos(self.gb)
            entry = dict(call=self.ep.calls, tool=name, input=inp, result=result, buttons=self.ep.buttons,
                         pos=pos, map=self.gb.state().map_id)  # pos/map: logging only, never shown to Claude
            self.ep.log.append(entry)
            self.history.append(f"{self.ep.calls}. {name}({json.dumps({k: v for k, v in (inp or {}).items() if k != 'note'})}) -> {result}")
            if verbose:
                print(f"[{self.ep.calls:3d}] {name} {inp.get('buttons') or inp.get('place') if inp else ''} -> "
                      f"{result} | pos {pos} | ${self.ep.cost:.3f}", flush=True)
            if self.task.done(self.gb):
                self.ep.success = True
                break
        self.ep.log.append(dict(secs=time.time() - t0))
        return self.ep


class ScriptedBrain:
    """Dummy brain for offline tests: replays a fixed list of (tool, input)."""

    def __init__(self, plan: list[tuple[str, dict]]):
        self.plan, self.i = plan, 0

    def decide(self, system, tools, content):
        step = self.plan[min(self.i, len(self.plan) - 1)]
        self.i += 1
        return step[0], step[1], {}

    def cost(self, tokens):
        return 0.0


class ClaudeBrain:
    """One stateless Messages API request per decision."""

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "low"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.effort = model, effort

    def decide(self, system, tools, content):
        kwargs = dict(
            model=self.model,
            max_tokens=4000,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            tools=tools,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": content}],
        )
        if self.model != "claude-haiku-5-5":  # refusal fallbacks (not offered for Haiku)
            r = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                                 **kwargs)
        else:
            r = self.client.messages.create(**kwargs)
        u = r.usage
        usage = dict(input=u.input_tokens, output=u.output_tokens,
                     cache_read=u.cache_read_input_tokens or 0, cache_write=u.cache_creation_input_tokens or 0)
        if r.stop_reason == "refusal":
            return None, {}, usage
        block = next((b for b in r.content if b.type == "tool_use"), None)
        return (block.name, dict(block.input), usage) if block else (None, {}, usage)

    def cost(self, tokens):
        return api_cost(self.model, tokens)


class ClaudeCodeBrain:
    """One `claude -p` call per decision, on the user's Claude subscription.

    Our system prompt replaces Claude Code's (`--system-prompt`), built-in tools are off
    (`--tools ""`), MCP servers are skipped, and the answer is one JSON object that names the
    action, so this stays a minimal harness. The tool descriptions go into the system prompt.
    """

    def __init__(self, model: str = "claude-sonnet-5-5", cwd: str | None = None, timeout: int = 300):
        import tempfile

        self.model, self.timeout = model, timeout
        self.cwd = cwd or tempfile.mkdtemp(prefix="cc_brain_")  # empty dir: no CLAUDE.md, no project memory
        self.reported_cost = 0.0  # Claude Code's own API-price estimate (not billed on a subscription)

    @staticmethod
    def _schema(tools) -> dict:
        names = [t["name"] for t in tools]
        props = {"action": {"type": "string", "enum": names},
                 "buttons": {"type": "array", "items": {"type": "string", "enum": BUTTONS}, "maxItems": 10},
                 "note": {"type": "string"}}
        go = next((t for t in tools if t["name"] == "go_to"), None)
        if go:
            props["place"] = {"type": "string", "enum": go["input_schema"]["properties"]["place"]["enum"]}
        return {"type": "object", "properties": props, "required": ["action", "note"]}

    @staticmethod
    def _system(system, tools) -> str:
        lines = [system, "", "Actions (answer with one JSON object; `action` names one of these):"]
        for t in tools:
            args = [k for k in t["input_schema"]["properties"] if k != "note"]
            lines.append(f"- {t['name']} (fields: {', '.join(args)}, note): {t['description']}")
        return "\n".join(lines)

    def decide(self, system, tools, content):
        import subprocess

        cmd = ["claude", "-p", "--model", self.model, "--system-prompt", self._system(system, tools),
               "--tools", "", "--strict-mcp-config", "--no-session-persistence",
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--json-schema", json.dumps(self._schema(tools))]
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        r = subprocess.run(cmd, input=json.dumps(msg) + "\n", capture_output=True, text=True, cwd=self.cwd,
                           timeout=self.timeout)
        res = next((o for o in map(_json_or_none, r.stdout.splitlines()) if o and o.get("type") == "result"), None)
        if res is None:
            raise RuntimeError(f"claude -p failed (rc {r.returncode}): {r.stderr[-500:]}")
        u = res.get("usage") or {}
        usage = dict(input=u.get("input_tokens", 0), output=u.get("output_tokens", 0),
                     cache_read=u.get("cache_read_input_tokens", 0), cache_write=u.get("cache_creation_input_tokens", 0))
        self.reported_cost += res.get("total_cost_usd") or 0.0
        out = res.get("structured_output")
        if res.get("is_error") or not isinstance(out, dict):
            return None, {}, usage
        name = out.get("action")
        inp = {k: v for k, v in out.items() if k != "action"}
        return name, inp, usage

    def cost(self, tokens):
        return api_cost(self.model, tokens)


def _json_or_none(line: str):
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def api_cost(model: str, tokens: dict) -> float:
    """What the tokens would cost at API prices (on a subscription this is an estimate, not a bill)."""
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (tokens["input"] * pin + tokens["output"] * pout + tokens["cache_read"] * 0.1 * pin
            + tokens["cache_write"] * 1.25 * pin) / 1e6
