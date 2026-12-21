"""Milestone 4 runner: Claude (or a scripted dummy) plays a task, with or without legs.

    # offline test, no API calls
    uv run python scripts/claude_play.py --brain scripted --mode nav --legs jepa
    # real runs (need Anthropic API credentials)
    uv run python scripts/claude_play.py --brain claude --model claude-sonnet-5-5 --mode minimal
    uv run python scripts/claude_play.py --brain claude --model claude-sonnet-5-5 --mode nav --legs jepa
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_nav import make_navs  # noqa: E402

from gb_nav_jepa.agent import TASKS, ClaudeBrain, ClaudeCodeBrain, Harness, Places, ScriptedBrain  # noqa: E402
from gb_nav_jepa.emu import GameBoy  # noqa: E402

LEGS = {"bfs": "bfs", "jepa": "topo-k5+jepa-latent-n2-b"}

SCRIPTS = {
    "nav": [("go_to", {"place": "viridian_city_south", "note": "walk north"}),
            ("go_to", {"place": "viridian_pokecenter_door", "note": "to the center"}),
            ("press", {"buttons": ["up"], "note": "enter"})],
    "minimal": [("press", {"buttons": ["up"] * 10, "note": "walk north"})],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", default="roms/red.gb")
    ap.add_argument("--task", default="pokecenter", choices=sorted(TASKS))
    ap.add_argument("--mode", default="nav", choices=["minimal", "nav"])
    ap.add_argument("--legs", default="jepa", help="bfs | jepa | any eval_nav navigator name")
    ap.add_argument("--ckpt", default="runs/jepa_v7/latest.pt")
    ap.add_argument("--topo", default=None, help="memory file for topo* legs (default: next to the ckpt)")
    ap.add_argument("--brain", default="scripted", choices=["scripted", "claude", "claude-code"],
                    help="claude = Anthropic API; claude-code = `claude -p` on the Claude subscription")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max_calls", type=int, default=100)
    ap.add_argument("--max_buttons", type=int, default=3000)
    ap.add_argument("--max_cost", type=float, default=5.0, help="stop starting episodes once total $ exceeds this")
    ap.add_argument("--out", default="runs/claude_play")
    ap.add_argument("--pointing", action="store_true", help="nav mode: add walk_to (screen grid) + remember_place")
    ap.add_argument("--keep_places", action="store_true",
                    help="places remembered in one episode stay for the next ones (default: reset per episode)")
    ap.add_argument("--no_repel", action="store_true", help="wild battles on (default: repel keeps them away)")
    ap.add_argument("--window", action="store_true", help="show the game in a window (real time)")
    ap.add_argument("--speed", type=int, default=1, help="emulation speed with --window (1 = real time)")
    args = ap.parse_args()

    base_places = Places.load()
    places = base_places.copy()
    legs = make_navs([LEGS.get(args.legs, args.legs)], args.ckpt, 4, topo=args.topo)[0] if args.mode == "nav" else None
    gb = GameBoy(args.rom, window="SDL2", speed=args.speed) if args.window else GameBoy(args.rom)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.task}_{args.mode}{'-' + args.legs if legs else ''}{'-point' if args.pointing else ''}" + \
          f"{'-keep' if args.keep_places else ''}{'-norepel' if args.no_repel else ''}_{args.brain}" + \
          (f"-{args.model}" if args.brain != "scripted" else "")
    total = 0.0
    rows = []
    for e in range(args.episodes):
        if total > args.max_cost:
            print(f"budget reached (${total:.2f}); stopping")
            break
        if args.brain == "scripted":
            brain = ScriptedBrain(SCRIPTS[args.mode])
        elif args.brain == "claude":
            brain = ClaudeBrain(args.model, args.effort)
        else:
            brain = ClaudeCodeBrain(args.model)
        if not args.keep_places:
            places = base_places.copy()
        ep = Harness(gb, TASKS[args.task], args.mode, legs, places, pointing=args.pointing,
                     repel=not args.no_repel).run(brain, args.max_calls, args.max_buttons)
        total += ep.cost
        rows.append(asdict(ep))
        print(f"episode {e}: success {ep.success} | Claude calls {ep.calls} | buttons {ep.buttons} "
              f"(Claude {ep.claude_buttons}, navigator {ep.nav_steps}) | go_to {ep.go_to_arrived}/{ep.go_to} "
              f"arrived | walk_to {ep.walk_to_arrived}/{ep.walk_to} | remembered {ep.remembered} | ${ep.cost:.3f}")
    gb.close()
    path = out / f"{tag}.json"
    spec = dict(legs=legs.name if legs else None, topo=getattr(getattr(legs, "mem", None), "info", None))
    path.write_text(json.dumps(dict(args=vars(args), legs_spec=spec, episodes=rows), indent=1, default=str))
    n = len(rows)
    print(f"{tag}: success {sum(r['success'] for r in rows)}/{n}, total ${total:.2f} -> {path}")


if __name__ == "__main__":
    main()
