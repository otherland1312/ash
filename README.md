# gb-nav-jepa

Project B from the handover: replace the hand-written navigator in a
Claude-plays-a-Game-Boy-RPG setup with a learned JEPA world model, and measure
whether it gets stuck less.

Claude keeps language jobs (dialogue, menus, battles, choosing sub-goals). The
JEPA navigator only moves the player towards a sub-goal (a goal screenshot or
position).

## Legal

Code only. No ROM, save states, recorded frames or screenshots go in git
(see `.gitignore`). Use a dump of your own cartridge, see `roms/README.md`.

## Milestones

| # | Goal | Status |
|---|------|--------|
| 1 | PyBoy running, RAM addresses for position and map verified, dataset recorder | done 2026-11-22: 15/15 checks, recorder 248 steps/s |
| 2 | EB-JEPA tutorial reproduced, then trained on game frames; LeWM as second world model | done: game frames 2026-11-22; tutorial planning success 80-85% in Two Rooms from epoch 2 (full 12 epochs still running); LeWM trained 2026-11-23 |
| 3 | Pallet Town → Viridian City reliably with the JEPA navigator | done 2026-11-23: whole route from one goal screenshot, 98% on 300 random pairs (topological memory + JEPA MPC), see Results |
| 4 | Claude planner on top, comparison table, blog post | |

Comparison on the same sub-goals: Claude + path search on the walkability
grid vs. Claude + JEPA navigator vs. Claude with buttons only. Metrics: steps
per sub-goal, stuck rate, failures in caves and mazes.

World-model candidates for the navigator (same data, same compute):

| Model | Why |
|-------|-----|
| [EB-JEPA](https://github.com/facebookresearch/eb_jepa) | single-GPU examples, the handover's default |
| [LeWorldModel (LeWM)](https://arxiv.org/abs/2603.19312) | ~15M params, end-to-end from pixels, 2 loss terms (anti-collapse Gaussian regulariser), few GPU hours, plans up to 48x faster than foundation-model world models; [code + checkpoints](https://github.com/lucas-maes/le-wm) |
| frozen V-JEPA 2 + own predictor | reuse `../world-models` |

## Results

**Dataset `nav_v1`** (2026-11-22): 800 episodes x 128 steps, sticky random policy, repel on,
4 start states (Pallet Town, Route 1 south/mid, Viridian south) = 102k steps, 76 MB.

**Baseline navigator** (BFS on the on-screen walkable grid): Pallet Town -> Viridian City in 86 steps.

**EB-JEPA on game frames, `jepa_v1`** (`scripts/train_jepa.py`, 2.7M params, 10 epochs, ~14 min
on RTX 5070 Ti). Held-out episodes, mean absolute error in tiles of global (x, y):

| Metric | Error |
|--------|-------|
| probe on encoder embedding | 0.22 |
| probe after 1 predicted step | 0.59 (baseline "player did not move": 0.29) |
| probe after 8 predicted steps | 1.00 (baseline "player did not move": 1.70) |

The representation encodes position from pixels alone. The predictor beats "no movement" over
8 steps but not over 1 step: single presses often do not move the player, and the probe was trained
on encoder embeddings, not predicted ones.

**`jepa_v2`**: 20 epochs, probe also trained on predicted embeddings (`--probe_pred`):
probe 0.22, 1 step 0.25 (now below "no movement" 0.29), 8 steps 0.41 tiles.

### Milestone 3: navigation (2026-11-22/23)

Navigators (`src/gb_nav_jepa/planner.py`, `topo.py`), all moving one button press at a time:

| Navigator | Input at test time | How |
|-----------|--------------------|-----|
| `bfs-baseline` | walkable grid + RAM position + goal position (privileged) | BFS on the on-screen grid towards the goal, visit penalty |
| `jepa-latent` | pixels + goal screenshot | MPC: all 4^4 move sequences rolled out in the world model, cost = embedding distance to the goal screenshot |
| `jepa-probe` | pixels + goal screenshot | same, cost = tile distance of probe readouts (probe saw RAM only in training) |
| `-n8` / `-b` | pixels | novelty penalty near embeddings of visited screens / no repeat of presses that left the embedding unchanged |
| `topo-k5+…` | pixels + goal screenshot + recorded frames | topological memory: graph over embeddings of all recorded frames (3.4k nodes, directed edges from transitions), Dijkstra to the goal, local MPC to the node 5 hops ahead |

**Route legs** (13 waypoints Pallet Town -> Viridian City, ~6 tiles apart; success = within 1 tile):

| Leg length | BFS baseline | jepa-latent-n8-b | topo-k5 + jepa-latent-n8-b |
|------------|-------------|------------------|----------------------------|
| ~6 tiles | 100% | 100% | 100% |
| ~12 tiles | 100% | 100% | 100% |
| ~18 tiles | 100% | 60% | 100% |
| ~36 tiles | 100% | 7% | 100% |
| whole route, one goal screenshot (54 tiles) north / south | 71 / 133 steps | fails | 77 / 61 steps |

Southwards the JEPA navigator jumps down ledges (one-way shortcuts it learned from the random
walks); the baseline's walkable grid treats ledges as walls, hence 61 vs 133 steps. A baseline with
an explicit ledge rule would close that gap.

**300 random start/goal pairs** (80 random positions, `states/testset.npz`). Step budget
2.5 x true walking distance + 10, from a directed tile graph of all recorded moves
(`scripts/geodesic.py`; the first version used 4 x Manhattan distance, which made some short
pairs behind ledges unsolvable). SPL = success weighted by walking distance / steps taken.

| Navigator | world model | short <10 | mid 10-24 | long >=25 | success | SPL |
|-----------|-------------|-----------|-----------|-----------|---------|-----|
| bfs-baseline (privileged) | – | 96% | 91% | 95% | 94% | 0.80 |
| jepa-latent-n8-b | EB-JEPA v3 | 100% | 62% | 10% | 44% | 0.38 |
| jepa-probe-n2-b | EB-JEPA v3 | 100% | 85% | 32% | 62% | 0.55 |
| jepa-latent-n8-s3-b | LeWM v1 | 86% | 40% | 16% | 37% | 0.26 |
| jepa-probe-n2-b | LeWM v1 | 100% | 91% | 59% | **77%** | 0.64 |
| topo-k5 + jepa-latent-n8-b | EB-JEPA v1 / v2 / v3 | 98-100% | 97-99% | 95-98% | 97 / **99** / 98% | **0.90** |
| topo-k3 + jepa-latent-n8-s3-b | LeWM v1 | 100% | 98% | 99% | **99%** | 0.89 |
| random | – | 14% | 1% | 0% | 3% | 0.01 |

Paired, topo-k5 (EB-JEPA) vs. baseline: v2 success 19 wins / 4 losses (McNemar p = 0.003),
v3 17 / 4 (p = 0.007), v1 19 / 10 (p = 0.14); SPL +0.10 for all three (95% CI about +0.06 to
+0.14, Wilcoxon p < 1e-6). Caveat: the baseline only sees the current screen and treats ledges as
walls; a full-map planner with ledge rules would come close to 100%.

Failure modes: the baseline pushes into NPCs its grid calls walkable and oscillates in dead ends
(it sees one screen). The topological planner fails where the recorded data does not cover the way
(v1: a goal on a ledge row in north Viridian, fixed by more Viridian data in v2/v3). Single image
goals need a goal *set* in the graph: the spawn screen "facing down" is a node no walk ever enters.

**EB-JEPA vs. LeWM** (same data `nav_v2`, same probe, held-out episodes, tiles):

| | params | probe | 1 step | 8 steps | topo nodes / purity |
|-|--------|-------|--------|---------|---------------------|
| EB-JEPA v3 (IMPALA + GRU, 20 epochs, 33 min) | 2.7M | 0.27 | 0.31 | 0.45 | 4088 / 94% |
| LeWM v1 (ViT-Tiny + transformer, SIGReg, 30 epochs, 64 min) | 17.9M | 0.30 | 0.32 | **0.38** | **1449 / 99.6%** |

LeWM predicts better over longer horizons and its embeddings are almost one node per walkable
tile (facing and NPC movement are ignored), so its probe planner is the best navigator without
memory. Planning directly on its embedding distance is weaker than with EB-JEPA.

### Generalisation: unseen Route 22 (2026-11-23)

60 test positions in the western part of Route 22 (global x -48..-28), which no training episode
reached; 150 pairs, budget 6 x Manhattan distance.

| Navigator | EB-JEPA v3 | LeWM v1 | |
|-----------|-----------|---------|-|
| bfs-baseline | | | 74% |
| jepa-latent (local MPC only) | 36% | 19% | |
| jepa-probe | 29% | 18% | |
| topo-k5, no unknown-terrain check | 17% | 19% | |
| topo-k5 + unknown-terrain check | 36% | 19% | |
| + online memory, 3 x 300 / 3 x 1000 exploration steps | 31% / 29% | 19% / 19% | |
| random | | | 17% |

The world models do not transfer to terrain they were not trained on. The memory made it worse
until the planner learned to detect unknown screens (nearest node > 2.0 away: known screens are
<= 0.9, unseen >= 2.25) and fall back to local planning. Online memory does not help: 3,003 explored
frames add only 194 (EB-JEPA) / 66 (LeWM) nodes, because the encoders map unseen screens onto a
few points. Generalisation needs training data from the area (or much more diverse data), not a
better planner.

**Test of that claim: v4 trained with Route 22.** EB-JEPA v4 = same recipe as v2/v3, trained on
`data/nav_v3` (nav_v2 + 400 random episodes started on Route 22, 39k Route 22 steps; 20 epochs,
probe 0.22 / unroll k=1 0.24 / k=8 0.42 tiles; memory 4,325 nodes). Same 150 pairs, now with
geodesic budgets (`states/testset_r22_geo.npy`):

| Navigator | short (64) | mid (50) | long (36) | all | SPL |
|-----------|-----------|----------|-----------|-----|-----|
| bfs-baseline | 98% | 64% | 39% | 73% | 0.68 |
| random | 27% | 2% | 0% | 12% | 0.06 |
| v3 jepa-latent / topo-k5 (not trained on Route 22) | 61% | 28% | 0% | 35% | 0.32 |
| **v4 jepa-latent** | 98% | 100% | 22% | **81%** | **0.78** |
| v4 jepa-probe | 100% | 100% | 22% | 81% | 0.76 |
| v4 topo-k5 | 98% | 100% | 22% | 81% | 0.76 |

Training data fixes short and mid pairs (35% -> 81%, now above the BFS baseline). Long pairs stay
at 22%, and the memory adds nothing there. Diagnosis of the 28 long failures:

- All go south -> north: from the 2-tile corridor (y -13/-14) to the upper area (y -20..-24).
  The true route goes east along the corridor and turns north through one gap at x ~ -17.
  Every failure reaches x -18..-13 and then oscillates along y -13 between x -28 and -18. None
  takes the turn.
- The graph is correct: Dijkstra hop counts match the geodesic distances (e.g. 52 vs 56).
- Localisation is correct: all 60 test screens are known (nearest node 0.29, v3: 8.3), and
  every recorded corridor frame maps to a node whose majority position is within 1 tile.
- Not the cause (all still 22% on long pairs): memory radius 0.5 (7,643 nodes, purity 0.99
  instead of 0.90), lookahead k = 1 / 2 / 10, no novelty penalty, no blocked-move memory.

- Not the cause either: probe cost under the memory (topo-k5/k2 + jepa-probe), also 22%.
- Direction split (long and mid pairs that cross between the corridor and the upper area):
  south -> north BFS 14/28, JEPA 0/28; north -> south BFS 0/26 (ledges), JEPA 26/26.
- Cause: **training data**. BFS turns north at exactly x = -17. In 206k recorded frames the step
  (-17,-14) -> (-17,-15) happens 12 times (corridor tiles: 100-400 visits each), and the tiles
  north of the gap have single- or double-digit visit counts. Random exploration rarely squeezes
  through a 1-tile gap, so the model has barely seen it as passable.

**Fix test: v5 with targeted gap data.** `scripts/make_gap_states.py` makes 4 start states in and
around the gap; 400 more random episodes from them (`data/nav_v4` = nav_v3 + `ep_03000+`). The step
through the gap now occurs 157 times (was 12). EB-JEPA v5, same recipe, 20 epochs: probe 0.29 /
unroll k=1 0.30 / k=8 0.46 tiles; memory 3,827 nodes. Same 150 pairs and budgets:

| Navigator | short | mid | long | all | SPL | south -> north |
|-----------|-------|-----|------|-----|-----|----------------|
| bfs-baseline | 98% | 64% | 39% | 73% | 0.68 | 14/28 |
| v4 topo-k5 | 98% | 100% | 22% | 81% | 0.76 | 0/28 |
| **v5 topo-k5** | 98% | 100% | **72%** | **93%** | **0.81** | **18/28** |
| v5 jepa-latent (no memory) | 98% | 68% | 8% | 67% | 0.64 | 0/28 |
| v5 jepa-probe (no memory) | 100% | 100% | 22% | 81% | 0.74 | 0/28 |

Targeted data fixed it: long pairs 22% -> 72%, and the learned navigator now beats the BFS
baseline on Route 22 too (93% vs 73%). The local planners alone still never find the gap; the
memory, now with edges through it, does. Long-pair SPL is low (0.43): routes are found but slowly.

No regression on known terrain: v5 topo-k5 on the 300 known-terrain pairs 97% / SPL 0.87
(v2: 99% / 0.90; BFS baseline 94% / 0.80).

LeWM v2 on nav_v3 was stopped at epoch 4/30 (the system ran low on memory) and is not
evaluated.

### Milestone 4: Claude plays (2026-11-23)

`src/gb_nav_jepa/agent.py`, `scripts/claude_play.py`. One stateless Messages API request per
decision: task + text log of the last 20 actions + Claude's own note + current screenshot (3x
PNG). Claude answers with one tool call:

- `press(buttons, note)`: 1-10 buttons in order (both modes).
- `go_to(place, note)`: mode `nav` only; the legs (BFS or JEPA memory + planner) walk to one of
  8 named places (`scripts/make_places.py` -> `states/places.npz`: Pallet Town, Route 1, Viridian
  south/west, the Pokemon Center and Mart doors, Route 22 west). Up to 150 steps.

Claude never sees RAM. RAM is read only to score the task (e.g. map id 0x29 = inside the Viridian
Pokemon Center) and to tell `go_to` that it arrived (same rule for every navigator). Repel is on
in every mode (no wild battles), as in the navigation evaluation.

Offline check with a scripted dummy brain (go_to Viridian south, go_to Pokemon Center door, press
up): BFS legs 3 decisions / 81 buttons, JEPA legs 3 decisions / 85 buttons, both succeed.

Brain: Claude Sonnet 5.5 through `claude -p` on a Claude subscription (`--brain claude-code`):
our system prompt replaces Claude Code's, built-in tools are off, MCP servers are skipped, and the
answer is one JSON object (about 1,500 input tokens per call including the screenshot). `$` below
is what the tokens would cost at API prices; nothing is billed on the subscription. Reference:
Anthropic reported that Claude Fable 5 finished Pokemon FireRed from screenshots with a minimal
harness (no step or cost numbers published); we did not rerun it.

Tasks (start: Pallet Town, `free_pallet_town`), 5 episodes per setup (`runs/m4_v1`):

- `pokecenter`: enter the Viridian City Pokemon Center (its door is a named place).
- `school`: enter the Viridian school house (not a named place: Claude combines `go_to` with its
  own presses).

| Task | Setup | Success | Claude calls (mean / median) | Buttons (mean) | $ per episode |
|------|-------|---------|------------------------------|----------------|---------------|
| pokecenter | Sonnet alone | 3/5 | 81 / 48 | 281 | 0.49 |
| pokecenter | + BFS legs | 5/5 | 2 / 2 | 81 | 0.007 |
| pokecenter | + JEPA legs | 5/5 | 2 / 2 | 85 | 0.008 |
| school | Sonnet alone | 3/5 | 111 / 150 | 331 | 0.67 |
| school | + BFS legs | 5/5 | 7 / 6 | 103 | 0.05 |
| school | + JEPA legs | 5/5 | 9 / 7 | 122 | 0.06 |

With legs 20/20, alone 6/10 (Fisher exact p = 0.008). Calls limit 150 (alone) / 40 (with legs).

The 4 failures alone are stuck loops: in 3 of them Sonnet presses "up" against the same obstacle
in Pallet Town (tile (7, 42)) for 79-147 calls; in one it stays at (9, -27) in northern Viridian
for 91 calls. In one failed episode its last note says it is inside the school house; it is not.
With legs, Claude picks `go_to` first in every episode, and every `go_to` arrived.

Caveats: 5 episodes per cell; the BFS legs are as good as the JEPA legs on these tasks (both
inside the trained area); the place list contains the target door for `pokecenter`.

**Route 22 round trip** (`r22`, start `free_viridian_west`, `runs/m4_r22`): reach the upper part
of Route 22 (map 0x21, y <= -20), then enter the Viridian Pokemon Center. New place
`route_22_north` (-29, -24). JEPA legs = v5 (`runs/jepa_v5`), run on the CPU (`GBNAV_DEVICE=cpu`).

| Setup | Success | Claude calls (mean) | Buttons (mean) | $ per episode |
|-------|---------|---------------------|----------------|---------------|
| Sonnet alone | 1/5 | 122 | 277 | 0.70 |
| + BFS legs | 5/5 | 3 | 130 | 0.012 |
| + JEPA v5 legs | 5/5 | 3 | 179 | 0.013 |

Alone: in 3 of 4 failures Sonnet never left Viridian City, entered a building (twice the
Pokemon Center, once the school) and wrote "Task complete: visited upper Route 22" in its note.
It then pressed "b" until the call limit. In the fourth it walked south onto Route 1. With legs:
BFS 49 steps out / 80 back, JEPA 110 out / 68 back (it uses the ledges on the way back).

The task does not separate the legs: the upper area is reachable directly from Viridian's west
exit (around (-13, -21)), so the 1-tile gap is not needed. The big difference in the navigation
eval was north -> south from the upper area to the lower corridor (BFS 0/26, JEPA 26/26, ledges).

**Route 22 downhill** (`r22down`, start `free_r22_mid` (-29, -24), done: map 0x21, x <= -38,
y >= -14; `runs/m4_r22down`). The short way is over a ledge; BFS treats ledges as walls.

| Setup | Success | Claude calls (mean) | Buttons (mean) | $ per episode |
|-------|---------|---------------------|----------------|---------------|
| Sonnet alone | 5/5 | 3.6 | 21 | 0.016 |
| + BFS legs | 5/5 | 3.4 | 170 | 0.014 |
| + JEPA v5 legs | 5/5 | 1 | 19 | 0.003 |

JEPA legs: one `go_to`, 19 steps (over the ledge). BFS legs: the first `go_to` stops after 150
steps at (-18, -13) (detour through the gap, away from the goal); Claude then walks west with its
own presses or calls `go_to` again. Total 170 buttons every time. Alone, Sonnet sees the ledge and
the corridor on the screen and walks down and west in 3-4 calls.

So the learned legs beat BFS here on efficiency (9x fewer buttons, 3x fewer Claude calls), not on
success: Claude repairs a weak navigator, and a goal that is one or two screens away is easy for
Claude alone. Legs decide success on long trips over many screens (the Pallet -> Viridian tasks).

## Run

```bash
uv sync
# 1. verify RAM addresses + write start states (headless, ~seconds)
uv run python scripts/verify_ram.py --rom roms/red.gb
# 2. record random-policy episodes
uv run python scripts/record.py --rom roms/red.gb --episodes 200 --len 128
# build start states past Oak (walks Pallet -> Viridian with the BFS baseline)
uv run python scripts/make_states.py --rom roms/red.gb
# 3. train the EB-JEPA world model (needs ../eb_jepa cloned next to this repo)
uv run python scripts/train_jepa.py --epochs 20 --probe_pred --out runs/jepa_v2
# 4. navigation: route waypoints, random test positions, topological memory, evaluation
uv run python scripts/make_route.py
uv run python scripts/make_testset.py
uv run python scripts/build_topo.py --ckpt runs/jepa_v2/latest.pt
uv run python scripts/eval_nav.py --gap 12 --ckpt runs/jepa_v2/latest.pt --navs bfs topo-k5+jepa-latent-n8-b
uv run python scripts/eval_nav.py --testset states/testset.npz --pairs 300 --ckpt runs/jepa_v2/latest.pt \
    --navs bfs jepa-latent-n8-b jepa-probe-n2-b topo-k5+jepa-latent-n8-b
# watch / play, and save your own start state when the window closes
uv run python scripts/play.py --rom roms/red.gb --load states/pallet_town.state --save states/x.state
```

## Layout

```
src/gb_nav_jepa/
  ram.py    WRAM addresses (pret/pokered names) + RamState snapshot
  emu.py    PyBoy wrapper: tile-step actions, frames, state, walkable grid
  nav.py    BFS on the walkable grid (used to walk to start states)
  data.py   episodes -> EB-JEPA training windows, global coordinates
  wm.py     load a trained world model: encode frames, batched rollouts, probe
  planner.py  navigators: JepaPlanner (MPC), BfsNavigator (baseline), Random
  topo.py   topological memory over embeddings + TopoPlanner
scripts/
  verify_ram.py   milestone 1 checks, writes states/*.state
  record.py       dataset recorder -> data/<run>/ep_*.npz + meta.json
  make_states.py  start states past Oak, by walking
  make_explore_states.py  extra start states in north/west Viridian (dataset nav_v2)
  train_jepa.py   EB-JEPA world model on game frames + position probe
  train_lewm.py   LeWorldModel (../le-wm model code) on game frames, same probe
  make_route.py   13 waypoints Pallet Town -> Viridian City
  make_testset.py 80 random test positions
  build_topo.py   topological memory for a checkpoint
  eval_nav.py     navigator comparison on route legs or random pairs
  demo_gif.py     side-by-side GIF JEPA vs. baseline (runs/demo, local only)
  play.py         windowed play, save a start state
```

## Design notes

- One action = press 8 frames, release, wait until `wWalkCounter` is 0, settle
  8 frames. One direction press moves at most one tile, so transitions are clean.
- Frames are 144 × 160 grayscale. The overworld has no HUD, so no pixels leak
  RAM state. RAM state is privileged: training targets and evaluation only.
- PyBoy's Gen 1 wrapper gives `start_game()` (skips intro), `warp()` and the
  walkability grid. The grid is the input for the hand-written path-search
  baseline.
- Reuse from `../world-models`: frozen V-JEPA 2 encoder wrapper, latent MPC
  planner, and the lesson that a compact state readout beats predicting the raw
  latent for control.

## Known gaps

- A fresh game cannot leave Pallet Town northwards (Oak). `make_states.py` sets
  the `followed_oak_into_lab` flag and adds a Pokémon; story events after that
  are not consistent with a real playthrough.
- Warping to maps without a usable warp #0 (Route 1, Viridian) leaves wrong
  coordinates; reach them on foot instead.
- Indoor maps have no global coordinates (`data.MAP_OFFSETS`: Pallet, Route 1, Viridian, Route 22).
- Long Route 22 detours needed targeted data through a 1-tile gap (v5); random exploration alone misses narrow passages.
- PyBoy's `start_game()` only handles Blue's name lists; `GameBoy.start_new_game()`
  is a version-independent state machine over the game's screen buffer (wTileMap).
- If a `.ram` save file sits next to the ROM, PyBoy loads it and
  `start_game()` fails with "Continue game". Move it away for fresh starts.
