# ash

**Learned legs for an LLM agent.** A small JEPA world model and a topological memory, both
learned from pixels, walk a Game Boy RPG character (Pokémon Red) to wherever Claude points. Claude
keeps the language jobs (reading, choosing sub-goals, battles); the legs do the walking.

The Python package is `gb_nav_jepa` (the project's working name).

With these legs, the smallest Claude model (Haiku 5.5) gets from Viridian City through Viridian
Forest to Pewter City in **5/5 episodes, with 8 decisions and $0.003 per episode**. That matches
legs that cheat with full map knowledge. Without legs, it fails every time: 0/3 in 150 decisions.

The harness is minimal: at play time the agent sees only the screen. Game RAM is read only to
train probes and to score results.

> Research code, not a product. The ROM, save states, recorded frames and trained checkpoints are
> **not** included (see [What is not included](#what-is-not-included)). Every number below has to be
> regenerated locally from your own cartridge dump.

## Key results

| Claude Haiku 5.5, 5 episodes per row unless noted | Success | Decisions | $ / episode |
|---|---|---|---|
| Forest task (Viridian → Route 2 → Viridian Forest → Pewter), alone | 0/3 | 150 (limit) | 0.08 |
| same, + hand-written path search (BFS) legs | 0/3 | 150 (limit) | 0.11 |
| same, **+ learned legs (final)** | **5/5** | **8.2** (5-12) | **0.003** |
| same, + oracle legs (privileged ceiling) | 5/5 | 8.2 (7-9) | 0.003 |
| Trips to named places (2 tasks): alone vs. + legs (learned or BFS) | 2/10 vs. **20/20** | | Fisher p = 8e-6 |
| [PokeBench](https://github.com/Biabuyan/pokebench) S2 (wild battles on): alone vs. + earlier learned legs (v5) | 0/5 vs. **5/5** | 100 vs. 53 | 0.035 vs. 0.020 |

Navigation alone, final legs (goal = a screenshot, pixels only; success / SPL):

| Forest | Route 2 | Route 22 | Known terrain | Across buildings to Pewter | 7 places × 3 starts |
|---|---|---|---|---|---|
| 100% (0.94) | 100% (0.97) | 100% (0.67) | 100% (0.97) | 8/8 starts | 21/21 |

On 300 random start/goal pairs from the first stage, the memory-based legs reach 97-99%, against
94% for the screen-only path-search baseline (McNemar p = 0.003 for the best encoder).

**Caveats, read these with the numbers.**
- These areas were recorded and trained on.
- On **unrecorded** ground (north Pewter), the legs reach 3/4 goals after one exploration walk,
  0/4 before it. The exploration walk uses a privileged explorer that reads RAM. The same four goals
  were also used to develop the fixes, so 3/4 is not a held-out result.
- *n* is small: 3-5 episodes per cell.
- The BFS baseline sees one screen only and treats ledges as walls. A full-map planner would come
  close to 100%; that is what the oracle row shows.
- Story flags are set in RAM to open the road north and mark the forest trainers as beaten. A repel
  keeps wild battles off, except in the PokeBench test.
- `$` is the API-equivalent token cost. All runs went through the `claude` CLI (`--brain claude-code`).

The full record, with dates and every failed attempt, is in
[docs/LAB_NOTEBOOK.md](docs/LAB_NOTEBOOK.md).

## How it works

```mermaid
flowchart LR
  S[Screen pixels] --> C["Claude<br/>press / go_to / walk_to"]
  C -->|"go_to(place)"| L
  subgraph L [Learned legs]
    E[JEPA encoder] --> M["Topological memory<br/>key: latent + 8x8 thumbnail<br/>door context"]
    M -->|next node| P["Replay recorded button<br/>or MPC with the action predictor"]
  end
  S --> E
  P --> B[Buttons] --> G[PyBoy emulator]
  G --> S
  R[(Game RAM)] -.->|scoring and training targets only| X[Evaluator]
```

- **World model** ([EB-JEPA](https://github.com/facebookresearch/eb_jepa) recipe, 2.7M params): an
  IMPALA CNN encoder plus a GRU predictor that imagines the next embedding for each button. It was
  trained on 512k frames of random play.
- **Local planner (MPC)**: the planner imagines all 4^4 button sequences and scores each by its
  embedding distance to the goal screenshot, with a novelty bonus. It presses the first button,
  then plans again.
- **Topological memory**: a graph over recorded frames. Each node is keyed by embedding plus an
  8×8 thumbnail. The latent part of the distance is capped, because the encoder is unreliable on
  unseen screens. Edges come from recorded moves. Indoor screens match only after the same door.
  Dijkstra finds the route. The legs replay the recorded button for each edge and fall back to MPC
  if the screen does not change.
- **Claude's tools**: `press(buttons)`, `go_to(place)` (named places with a goal screenshot) and
  `walk_to(col, row)` (point at a tile on a grid drawn over the screenshot). Each decision is one
  stateless request: task, last 20 actions, Claude's own note and the current screenshot.

Design notes and known gaps: [docs/design.md](docs/design.md).

## What is not included

| Not in this repo | Why | How to get it |
|---|---|---|
| ROM | copyrighted | dump your own cartridge, see [roms/README.md](roms/README.md) |
| Save states, recorded frames, screenshots, GIFs | contain game imagery | generated locally by the scripts below |
| Trained checkpoints and memories (`runs/jepa_*`) | trained on game frames | train locally (Reproduce, step 3) |
| Datasets (`data/nav_v*`) | game frames | recorded locally (Reproduce, step 2) |

Included: all code, and the Claude run logs (`runs/m4_*/*.json`: tool calls, Claude's notes,
token counts; no images).

## Requirements

- Linux, Python 3.12, [uv](https://docs.astral.sh/uv/).
- Pokémon Red (English, Game Boy) as `roms/red.gb`.
- One NVIDIA GPU for training. An RTX 5070 Ti (16 GB) was used; one training run takes 14-33 min.
  `pyproject.toml` pins the CUDA 12.8 PyTorch wheels; edit `[tool.uv.sources]` for another CUDA
  version. Navigation and play also run on the CPU (`GBNAV_DEVICE=cpu`).
- The EB-JEPA code next to this repo (the model classes are imported from it):

  ```bash
  git clone https://github.com/facebookresearch/eb_jepa ../eb_jepa
  git -C ../eb_jepa checkout 966e61e9285b   # version used here
  ```

  Optional, only for the LeWM comparison (`scripts/train_lewm.py`):
  `git clone https://github.com/lucas-maes/le-wm ../le-wm` (commit `8edfeb336732`).
- For Claude runs, use either the `claude` CLI logged in (`--brain claude-code`, used for all
  results here) or `ANTHROPIC_API_KEY` with `uv sync --extra api` (`--brain claude`).

## Reproduce

```bash
uv sync

# 1. sanity: RAM addresses, start states (headless, seconds)
uv run python scripts/verify_ram.py --rom roms/red.gb
uv run python scripts/make_states.py --rom roms/red.gb          # walks past Oak, sets story flags

# 2. data: start states per area, then random-policy episodes from them
#    (nav_v1 -> nav_v5: Pallet/Route 1/Viridian, + north/west Viridian, + Route 22, + Route 22 gap,
#    + Route 2/forest/Pewter; make_*_states.py writes the start states for each area)
uv run python scripts/record.py --episodes 800 --len 128 --repel --out data/nav_v1
#    extend a dataset with --states <new start states> --ep_offset <n>

# 3. train the encoder; the final v8 = from scratch on nav_v5, then two fine-tunes
uv run python scripts/train_jepa.py --data data/nav_v5 --epochs 20 --probe_pred --out runs/jepa_v6
uv run python scripts/train_jepa.py --data data/nav_v5 --epochs 5 --lr 3e-4 --probe_pred \
    --init runs/jepa_v6/latest.pt --out runs/jepa_v7     # after adding the road episodes
uv run python scripts/train_jepa.py --data data/nav_v5 --epochs 5 --lr 3e-4 --probe_pred \
    --init runs/jepa_v7/latest.pt --out runs/jepa_v8     # after adding the Route 2 corridor episodes
uv run python scripts/train_indoor_probe.py runs/jepa_v8/indoor_probe.pt runs/jepa_v8/latest.pt

# 4. memory (door context + thumbnail key), places, evaluation
uv run python scripts/build_topo.py --ckpt runs/jepa_v8/latest.pt --data data/nav_v5 \
    --doors runs/jepa_v8/indoor_probe.pt --pix_w 0.5 --out runs/jepa_v8/topo_r1_doors_pix0.5.pt
uv run python scripts/make_places.py
uv run python scripts/eval_cross.py --navs topodr-k5+jepa-latent-n2-b --ckpt runs/jepa_v8/latest.pt \
    --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt

# 5. headline: Haiku on the forest task with the final legs
uv run python scripts/make_forest_states.py
uv run python scripts/claude_play.py --task forest --mode nav --pointing \
    --legs topodr-k5+jepa-latent-n2-b --ckpt runs/jepa_v8/latest.pt \
    --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt \
    --brain claude-code --model claude-haiku-5-5 --episodes 5 --max_calls 150 --out runs/m4_forest_final
```

The training commands in step 3 match the arguments stored in the checkpoints. The episode counts
per dataset stage and the evaluation behind each table are in the notebook. For a first look without training, step 5 also runs
with `--legs bfs` (hand-written path search) or `--mode minimal` (no legs).

## Limitations and open problems

- **Unseen ground.** The encoder's latent jumps on screens it never saw. The memory falls back to
  pixel thumbnails there, which works after one exploration walk, but the explorer is privileged.
  An explorer that works from pixels (Claude itself) is the next step.
- **Imagination is short.** MPC plans 4 steps ahead with an embedding distance that ignores walls.
  The memory does the long-range work. A learned steps-to-goal head is the planned fix.
- **Recognition, not walking, limits small models** on tasks without a named target: Haiku entered
  the wrong house and claimed success.
- **Small samples**, one game, one encoder family, tuned on the areas it was tested on.

## Layout

```
src/gb_nav_jepa/
  ram.py      WRAM addresses (pret/pokered names) + RamState snapshot
  emu.py      PyBoy wrapper: tile-step actions, frames, state, walkable grid
  nav.py      BFS on the walkable grid (used to walk to start states)
  data.py     episodes -> EB-JEPA training windows, global coordinates
  wm.py       load a trained world model: encode frames, batched rollouts, probe
  planner.py  navigators: JepaPlanner (MPC), PointWalker, BfsNavigator, OracleNavigator, Random
  topo.py     topological memory over embeddings + TopoPlanner (door context, replay, latent cap)
  agent.py    Claude harness: tools, observation, API and CLI brains, tasks
  eye.py      frozen V-JEPA 2 as an alternative memory key (eye test)
scripts/
  verify_ram.py         milestone 1 checks, writes states/*.state
  make_states.py        start states past Oak, by walking
  make_*_states.py      start states per area (explore, Route 22, gap, forest, road, Route 2)
  record.py             dataset recorder -> data/<run>/ep_*.npz + meta.json
  train_jepa.py         EB-JEPA world model on game frames + position probe
  train_indoor_probe.py indoor/outdoor probe on embeddings (door context)
  train_lewm.py         LeWorldModel (../le-wm) on game frames, comparison only
  make_route.py, make_testset.py, geodesic.py   route legs, random test positions, true distances
  make_places.py        named places with goal screenshots for go_to
  build_topo.py         topological memory for a checkpoint
  eval_nav.py           navigator comparison on route legs or random pairs
  eval_cross.py         go_to from many starts to one place (cross test, place grid)
  eval_explore.py       play-and-learn on unrecorded north Pewter
  eye_test.py, eye_vjepa.py   does an encoder give one place one fingerprint?
  claude_play.py        Claude plays a task with or without legs
  play.py               windowed play, save a start state
  dev/                  debugging traces and a demo GIF (local output only)
docs/
  LAB_NOTEBOOK.md       chronological research record, glossary of version names
  design.md             design notes and known gaps
runs/m4_*/              Claude run logs (JSON, no images)
```

## Built on

[EB-JEPA](https://github.com/facebookresearch/eb_jepa) (model and loss),
[LeWorldModel](https://github.com/lucas-maes/le-wm) (comparison),
[V-JEPA 2](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) (eye test),
[PyBoy](https://github.com/Baekalfen/PyBoy) (emulator),
[pret/pokered](https://github.com/pret/pokered) (RAM names),
[PokeBench](https://github.com/Biabuyan/pokebench) (task S2).

## Citation

```bibtex
@software{ash_2026,
  title  = {ash: learned JEPA legs for an LLM agent in a Game Boy RPG},
  author = {Moritz},
  year   = {2026},
  url    = {https://github.com/otherland1312/ash}
}
```

## License and legal

Code: [MIT](LICENSE). The license covers this code only. Pokémon is a trademark of Nintendo,
Creatures and Game Freak. This project is not affiliated with or endorsed by them, and it contains
no game assets. Use a dump of a cartridge you own.
