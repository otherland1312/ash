# Lab notebook

The full, chronological research record behind the [README](../README.md): every experiment,
including the ones that failed, with dates. Numbers here are the source for the README summary.

## Names used below

**Encoder checkpoints** (`runs/jepa_vN`, EB-JEPA: IMPALA CNN + GRU predictor, 2.7M params):

| Name | Data | What changed |
|---|---|---|
| v1 | nav_v1 | first model on game frames, 10 epochs |
| v2 | nav_v1 | 20 epochs, probe also trained on predicted embeddings |
| v3 | nav_v2 | same recipe, + north/west Viridian data |
| v4 | nav_v3 | same recipe, + Route 22 |
| v5 | nav_v4 | same recipe, + targeted episodes through a 1-tile gap on Route 22 |
| v6 | nav_v5 | same recipe, + Route 2, Viridian Forest, Pewter |
| v7 | nav_v5 + road episodes | v6 fine-tuned 5 epochs (`train_jepa.py --init`, lr 3e-4) |
| **v8** | nav_v5 + Route 2 corridor and gate-door episodes | v7 fine-tuned 5 epochs; per-step fade flag. **The final encoder.** |
| s075 | as v8 | trained from scratch, 15 epochs, time-similarity weight 0.75 instead of 12 (not adopted) |
| LeWM v1 | nav_v2 | LeWorldModel (ViT-Tiny + transformer, 17.9M params), comparison only |

**Datasets** (`data/nav_vN`, random-policy episodes from start states): nav_v1 Pallet Town,
Route 1, Viridian; nav_v2 + north/west Viridian; nav_v3 + Route 22; nav_v4 + Route 22 gap;
nav_v5 + Route 2, Viridian Forest, Pewter (later grown in place by the v7 and v8 episodes). Details in the sections below.

**Navigator names** (`eval_nav.py --navs`): `topo[d][r]-k<K>+jepa-{latent|probe}-n<N>-b[-s<S>]`

- `topo`: topological memory over recorded frames (Dijkstra over memory nodes), `d` door context
  (indoor screens matched only after the same door), `r` replay (press the recorded button of the
  next memory edge; local planner as fallback). `k<K>`: look K nodes ahead as the local goal.
- `jepa-latent`: the local MPC planner scores imagined futures by distance to the goal embedding;
  `jepa-probe`: by distance of a learned position readout. `n<N>`: novelty weight, `b`: blocked
  buttons are excluded, `s<S>`: sampling variant (LeWM).
- `bfs`: hand-written baseline, shortest path on the walkable grid of the current screen
  (privileged). `oracle`: shortest path over all recorded RAM transitions (privileged, ceiling).

"Final legs" = v8 + replay + door context + thumbnail memory key (`topo_r1_doors_pix0.5.pt`) with
the latent cap (`LAT_CAP`).

## Milestones

| # | Goal | Status |
|---|------|--------|
| 1 | PyBoy running, RAM addresses for position and map verified, dataset recorder | done 2026-11-22: 15/15 checks, recorder 248 steps/s |
| 2 | EB-JEPA tutorial reproduced, then trained on game frames; LeWM as second world model | done: game frames 2026-11-22; tutorial planning success 80-85% in Two Rooms from epoch 2; LeWM trained 2026-11-23 |
| 3 | Pallet Town → Viridian City reliably with the JEPA navigator | done 2026-11-23: whole route from one goal screenshot, 97-99% on 300 random pairs (topological memory + JEPA MPC), see Results |
| 4 | Claude planner on top, comparison table | done 2026-11-23 to 12-05: see Milestone 4 / 4b and the forest task |

Comparison on the same sub-goals: Claude + path search on the walkability
grid vs. Claude + JEPA navigator vs. Claude with buttons only. Metrics: steps
per sub-goal, stuck rate, failures in caves and mazes.

World-model candidates for the navigator (same data, same compute):

| Model | Why |
|-------|-----|
| [EB-JEPA](https://github.com/facebookresearch/eb_jepa) | single-GPU examples; used for all final results |
| [LeWorldModel (LeWM)](https://arxiv.org/abs/2603.19312) | ~15M params, end-to-end from pixels, 2 loss terms (anti-collapse Gaussian regulariser), few GPU hours, plans up to 48x faster than foundation-model world models; [code + checkpoints](https://github.com/lucas-maes/le-wm) |
| frozen V-JEPA 2 | tested as a memory key only (eye test, last section) |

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
is what the tokens would cost at API prices; nothing is billed on the subscription.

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

### Milestone 4b: a small model (Haiku 5.5) and a pointing tool (2026-11-23)

Same harness and tasks, Claude Haiku 5.5 (`runs/m4_haiku`; JEPA legs = v5 on the CPU):

| Task | alone | + BFS legs | + JEPA v5 legs |
|------|-------|-----------|----------------|
| pokecenter | 2/5 (120 calls, $0.072) | 5/5 (2 calls, $0.0005) | 5/5 (2 calls, $0.0005) |
| r22 | 0/5 (150 calls) | 5/5 (3 calls) | 5/5 (3 calls) |
| school | 0/5 (150 calls) | 2/5 | 1/5 |

Tasks whose target is a named place: with legs 20/20, alone 2/10 (Fisher p = 8e-6). Sonnet 5.5 on
the same: with legs 20/20, alone 4/10. The legs make the smallest model as reliable as the larger
one on these trips, at about 1/14 of Sonnet's cost per episode.

`school` is different: the target is not a named place, and Haiku fails at recognising it, not at
walking. Two houses fit the task text ("north-west of the Poke Mart"): the school (map 0x2B, door
near (11, -23)) and the nickname house (0x2C, door near (10, -27)). Haiku entered 0x2C three times
and wrote "Task complete: ... chalkboard at the top, desks" (it is a dining table). The task text is
ambiguous (our mistake); it is kept unchanged so the Sonnet runs (5/5 with legs) stay comparable.

**Pointing tool** (`--pointing`, `runs/m4_point`): the screenshot gets a red tile grid (columns
0-9, rows 0-8, player at (4, 4)) and Claude gets `walk_to(col, row)` and `remember_place(name)`.

- BFS legs walk to RAM position + offset. JEPA legs use a pixel-only `PointWalker`
  (`planner.py`): dead reckoning from screen scrolls (a step scrolls the screen by 16 px; compare
  0/1/2-tile shifts, never "no change" alone, because repeating textures look unchanged), the map
  memory while > 3 tiles away, and direct steps along the known remaining offset for the last 3
  tiles (the probe-cost MPC dithers within 1-2 tiles of a target: the learned position is not
  precise to a tile).
- Scripted check, 48 random visible targets on 8 screens: BFS 48/48 (4.7 steps), PointWalker
  46/48 (5.6 steps). Intermediate versions: probe target only 40/48 (start estimate off by one tile
  in 18/48), + memory 40/48, + dead reckoning 38/48, + final approach 46/48.
- Haiku on `school` with pointing: JEPA 1/5, BFS 0/5, JEPA with places kept across episodes 3/5;
  together 4/15 vs 3/10 without pointing (p = 1.0). `walk_to` arrived in most calls; the failures
  are the wrong house and false "task complete" claims. `remember_place` was called twice, both
  times inside a building (refused: outdoors only), so the keep-places run tested nothing extra.

Finding: for a small model the bottleneck on these tasks is recognising and judging (which house,
am I done), not moving.

**PokeBench S2 comparison** (`--task s2 --no_repel`, `runs/m4_s2`). [PokeBench](https://github.com/Biabuyan/pokebench) S2 (leaderboard as checked on 2026-11-23): start on Route 1 just north of Pallet Town, enter the Viridian
Pokemon Center; their leaderboard: 100 turns, screenshot + press_buttons only, Haiku (version not
stated) 0/3, Sonnet 4.6 0/3, Gemini 3.5 Flash 2/3. Our version: same objective text and success
(map 0x29), 100 decisions, wild battles on (the start states had a repel active; `--no_repel` now
clears it), the legs stop when a battle starts (RAM wIsInBattle, a stop signal like the arrival
check) and Claude fights with `press`.

| Haiku 5.5 | Success | Decisions (mean) | $ per episode |
|-----------|---------|------------------|---------------|
| alone | 0/5 | 100 | 0.035 |
| + JEPA v5 legs + pointing | 5/5 | 53 | 0.020 |

Alone: 3 runs end inside a battle with a wild Pidgey (pressing "a" for dozens of turns), 2 never
find the way north on Route 1. With legs: 7-20 battle stops per run; most decisions are battle
handling, including `go_to` calls during a battle that return at once. Differences to PokeBench:
our Squirtle is level 8 (theirs: the starter, probably level 5), our log is 20 actions + a note
(theirs: 10 turns), and our start is a few tiles further north.

### New area by recording + retraining: Route 2 and Viridian Forest (2026-11-24)

`scripts/make_forest_states.py` sets the story flags that open the road north of Viridian, walks
Route 2 -> gate -> forest -> gate -> Pewter with the BFS baseline and a frontier explorer
(setup only), and saves start states every 20 new tiles (forest: 290 tiles, 14 states).
`data/nav_v5` = nav_v4 + 1,200 random episodes from these states (forest 92k frames, Route 2 30k,
Pewter 11k, gates 12.5k). `runs/jepa_v6`: same recipe, 20 epochs. Its position probe is worse
than v5 (0.78 vs 0.29 tiles on the validation set, which now includes the forest: many forest
screens look the same).

| Navigator (geodesic budget) | Forest, 150 pairs | Route 2, 100 pairs | Known terrain, 300 pairs |
|---|---|---|---|
| BFS baseline | 25% (SPL 0.23) | 61% (0.60) | |
| v5 topo (forest never seen) | 1% (0.01) | 12% (0.10) | 97% (0.87) |
| v6 JEPA without memory | 26% (0.22) | 38% (0.32) | |
| v6 topo + JEPA | **36% (0.32)** | 38% (0.31) | 93% (0.83) |

The new area is learned from 1,200 random episodes: 1% -> 36% in the forest, better than the
screen-only BFS baseline (the forest is a maze; BFS sees only one screen). On Route 2 BFS is
better (open terrain). Long pairs on Route 2 cross a gate building: 0% for all navigators.
*Note (added after the 2026-11-24 review, see below): 38 of these 100 Route 2 pairs were impossible
(wormhole edges in the geodesic graph) and count as failures here, so the Route 2 numbers in this
and the next tables are too low. Later Route 2 tests use the fixed test set.*
Cost: a small drop on known terrain (97% -> 93%).

**A changed world: the old man's road.** With v6 legs, Claude's `go_to` from Viridian north to
Route 2 failed 12/12. Imagining "up" at (9,-24), v5 and v6 both stopped at y ~ -27: in the v4
recordings the old man lies across this road (blocked); after the story flags he is gone and the
road is open. Fix: record where the data is missing: `scripts/make_road_states.py` (4 states on the open
road) + 400 episodes, fine-tune v6 for 5 epochs (`train_jepa.py --init`, lr 3e-4) -> `runs/jepa_v7`
(probe 0.63 tiles). v7 imagines "up" past -27.

The legs then still turned back one tile before Route 2, at a sign: the novelty term (a penalty for
predicted screens close to screens already seen in this leg, summed over all of them) was 5.6-7.6,
the goal-distance differences between the moves only 0.3-1.5. On a road where all screens look
alike, every move looks "visited". Two changes: a bump (press that leaves the screen unchanged) no
longer counts as a second visit, and a smaller novelty weight. Same pairs as above, v7:

| topo + JEPA v7 | Forest | Route 2 | Known terrain |
|---|---|---|---|
| novelty 8 (old default) | 43% (SPL 0.37) | 42% (0.35) | 91% (0.81) |
| novelty 4 | 55% (0.49) | 44% (0.38) | 93% (0.84) |
| **novelty 2** (new default) | **75% (0.66)** | **49% (0.44)** | **98% (0.89)** |

Novelty 2 is better on all three sets, also on known terrain than v5 (97%, 0.87). Caution: the
weight was chosen on these test pairs (3 values tried). `go_to` also stops after 3 steps when the
legs' own memory has no path to the place (a different component, e.g. the other side of a gate
building) and says so, instead of walking 150 steps.

**Forest task with Claude (Viridian north -> Route 2 -> forest -> Pewter, `--task forest`, repel on,
forest trainers pre-marked as beaten by `make_forest_states.py`), Haiku 5.5, 150 decisions:**

| Haiku 5.5 | Success | Decisions | $ / episode |
|---|---|---|---|
| alone | 0/3 | 150 | 0.08 |
| + BFS legs + pointing | 0/3 | 150 | 0.11 |
| + JEPA v7 legs + pointing | 0/3 | 150 | 0.09 |
| + JEPA v8 door legs + pointing | 4/5 | 116 (87-150) | 0.08 |
| + JEPA v8 door + replay legs + pointing | 5/5 | 73 (45-104) | 0.05 |
| + JEPA v8 door + replay legs, thumbnail memory + checks + pointing | 5/5 | 24 (8-40) | 0.014 |
| + **same + fixed place screenshots, goal filter, loop breaker** + pointing | **5/5** | **8 (5-12)** | **0.003** |
| + oracle legs + pointing (ceiling), old place screenshots | 5/5 | 11 (7-23) | 0.005 |
| + **oracle legs + pointing (ceiling), fixed place screenshots** | **5/5** | **8 (7-9)** | **0.003** |

Oracle legs (`OracleNavigator`, privileged, evaluation only): shortest path over every recorded RAM
transition, through doors and gate buildings, replans when a move is blocked. They reach Pewter from
8/8 start points in one `go_to` (`scripts/eval_cross.py`). With them Haiku needs ~9 decisions: so
for this task the bottleneck is the legs, not the small model. The learned legs: 0/8 on the same
cross-building test.

An independent review (2026-11-24) found, and these are fixed:
- `GameBoy.step` returned in the middle of a door fade: black or half-drawn screenshots, and RAM showed
  the new map with the old x, y for some frames. Haiku saw "screen fully black" 17-40 times per
  episode. Now `step` waits until the fade is over and input is accepted (`_settle_warp`).
- These stale positions made wormhole edges in the geodesic graph (Route 2 north "connected" to the
  forest gate): 405 impossible test pairs on Route 2. `geodesic.py` now drops jumps > 2 tiles; the
  Route 2 "long" pairs were never real: the Route 2 tables above count 38 such impossible pairs as
  failures (0% for every navigator). On the 62 feasible pairs (count by the review, not re-run): BFS ~98%, v7 novelty 2 ~79%.
- Memory edges: tried building them from pixels only (black / fade frames bridged), so gates connect.
  Result: look-alike interiors (all small houses, the two identical forest gates) merge into shared
  nodes and create shortcuts that do not exist (Viridian north -> Pewter in 20 hops); legs then walked
  from Route 2 back into Viridian. Kept as `build_topo.py --pixel_edges`; the default stays the
  outdoor-only (RAM-filtered) memory. Next: door context (match indoor screens only against memory
  recorded after the same door).

**Door-context memory** (`build_topo.py --doors runs/jepa_v7/indoor_probe.pt`, navigator name
`topod-k5+...`, 2026-11-25). Pixels only at run time:
- *Fades:* black or half-faded screens (std < 40 or mean < 50) cut each recording into stretches.
- *Indoor probe:* an MLP on the embedding says indoor / outdoor (trained with RAM labels like the
  position probe; 99.8% on held-out episodes of recorded areas; on forest areas missing from the
  training half it fails, 36% of their frames called indoor: it recognises places, it does not
  generalise). A stretch is indoors by majority vote. A simple "every fade toggles inside/outside"
  rule was wrong in 9% of episodes (stairs: indoor -> indoor warps).
- *Buildings:* consecutive indoor stretches form a visit; its doors are the outdoor nodes just before
  and after. Visits that share a door are one building, and each building gets its own nodes, so
  look-alike interiors in different places no longer merge (v7: 19 buildings, 240 door / stairs
  edges, no shortcut: Viridian north -> Pewter 181 hops).
- *Planner:* tracks indoors / outdoors and the door it came through (`observe`, also on Claude's own
  presses), matches indoor screens only against that building's nodes, presses the recorded button
  on door edges, and indoors follows the recorded buttons along the path (the MPC wandered in the
  small gate rooms, where every screen is about equally close to the goal).

Cross-building test, `go_to pewter_city_south` (1,000 steps, `scripts/eval_cross.py`):

| Legs | From Viridian / Route 2 (3 starts) | From the forest (5 starts) |
|---|---|---|
| oracle (privileged) | 3/3 (209-225 steps) | 5/5 (27-163) |
| v7 outdoor-only memory | 0/3 | 0/5 |
| v7 pixel edges (no context) | 0/3 | 0/5 |
| **v7 door context** | 0/3 | **5/5** (34-247) |

From the forest the learned legs now walk through the maze, the gate building and Route 2 to Pewter
in one `go_to`. From the south they get lost on Route 2 before the gate, in a 1-tile corridor
(x = 7) that random walks rarely follow: same pattern as the Route 22 gap.

**v8: more recordings + fade flag + replay.** v8 = v7 fine-tuned on 400 more episodes along the
Route 2 corridor and the gate doors (`make_route2_states.py`, seed 41). The emulator now waits until
a warp fade ends (`_settle_warp`), so recordings no longer contain fade frames; instead `record.py`
stores a per-step `fade` flag and `build_doors` cuts the stretches there. Replay legs (`topodr`)
press the button recorded on the next memory edge, and fall back to MPC when the screen does not
change.

| Legs | Forest test | Route 2 test | Known terrain | Cross test (8 starts) |
|---|---|---|---|---|
| v8 door context (`topod`) | 80% (SPL 0.70) | 91% (0.78) | 98% (0.87) | 4/8 |
| v8 door + replay (`topodr`) | 77% (0.67) | 95% (0.83) | 96% (0.90) | 4/8 |
| BFS (privileged) | - | 100% (0.99) | - | - |

The south starts still fail on Route 2 before the gate (look-alike tiles around x 3-5, y 48-53).
With Haiku the replay legs are the better choice: 5/5 at ~half the decisions. Most progress comes
from short `walk_to` hops; `go_to` reaches the goal in only 1-9 of 10-21 calls per episode. Tried
and rejected: sub-goal lookahead k2/k3 (0-1/4), dropping edges that failed (1/8), position
sub-goals, cutting stretches at indoor-classifier flips.

**Look-alike screens on Route 2, fixed (thumbnail memory + four checks).** The south starts failed
because the encoder gives almost the same latent to screens that differ in ~45% of their pixels:
(8,44) north of the Route 2 ledge and (8,47)/(8,48) south of it (also the probe reads all three as
the same tile; likely the temporal-similarity term in the loss). The memory then holds a shortcut
over the ledge. A finer radius (0.7, 0.5) did not split these nodes (still 4/8).
Fixes in `TopoMemory` / `TopoPlanner` (pixels only at play time):

1. Memory key = [latent, 0.5 x 8x8-pooled screen] (`build_topo.py --pix_w 0.5`). Same tile, other
   facing: thumbnail L2 0.2-0.4; neighbouring tile: >= 2.6. Node purity 0.77 -> 0.99.
2. A recorded button that did not move us (thumbnail L2 < 1, not a frame hash: animated tiles)
   means we are not at that edge's start node: rule it out while we stand on this tile. If it was
   the nearest node, the edge is blocked (an item or NPC not in the recordings): drop it for this leg.
3. A new "here" may be at most 3 hops closer to the goal than the last one (the forest's south
   entrance looks like its north exit, 135 hops closer).
4. Buttons that did not move us are remembered per tile and passed to the local planner.

| Replay legs (v8) | Forest test | Route 2 test | Known terrain | Cross test (8 starts) |
|---|---|---|---|---|
| door memory, before the fixes | 77% (SPL 0.67) | 95% (0.83) | 96% (0.90) | 4/8 |
| door memory + checks 2-4 | 71% (0.66) | 95% (0.85) | 97% (0.91) | - |
| **thumbnail memory + checks** | **79% (0.76)** | **100% (0.98)** | **99% (0.95)** | **8/8** (27-227 steps) |
| oracle (privileged) | - | - | - | 8/8 (27-225) |

Without replay (`topod`) the cross test stays 4/8: checks 2 and 4 act on recorded-button presses.
With these legs Haiku needs 24 decisions instead of 73 on the forest task (oracle legs: 11).

**Why `go_to` still failed in the Haiku runs (fixed).** Haiku chains `go_to` over named places; 2 of
the 17 place screenshots were broken: `route_2_north` was black (state saved during a door fade) and
`viridian_forest_south` half black (map drawn row by row after a door). `make_places.py` now waits
120 frames before the screenshot. Also fixed in `TopoPlanner`:

- goal nodes: only nodes within +1.0 of the best match (before: always the 3 nearest, which for a
  bad screenshot included a node inside a Pewter house, so the legs walked north to Pewter);
- goal screenshots count as "in memory" up to distance 5.0 (current screen: 2.0);
- indoors in an unknown building (episode starts inside): use all indoor nodes, not none;
- loop breaker: a recorded edge pressed 3 times in one leg is dropped for that leg (two look-alike
  forest nodes whose recorded buttons pointed at each other).

| Replay legs (v8, thumbnail memory) | Forest test | Route 2 test | Known terrain | Cross (8) | 8 places x 3 starts |
|---|---|---|---|---|---|
| before these fixes | 79% (SPL 0.76) | 100% (0.98) | 99% (0.95) | 8/8 | 19/24 |
| **after** | **100% (0.94)** | **100% (0.97)** | **100% (0.96)** | **8/8** | **24/24** |

With these legs Haiku solves the forest task in 8.2 decisions (5-12), the same as with the oracle
legs on the same fixed place screenshots (8.2, 7-9; the earlier 11 used the broken screenshots):
every `go_to` arrives, so Haiku walks gate -> forest exit -> Route 2 north -> Pewter. Buttons per
episode: learned legs ~233, oracle 225-484.
All of this is on recorded terrain (Route 2 and the forest were recorded and trained on in v6-v8);
unseen areas are untested.

**Oracle check (fair):** Haiku with oracle legs on the fixed place screenshots: 5/5, 8.2 decisions
(7-9), $0.003 per episode; the learned legs above: 5/5, 8.2 (5-12), $0.003.

**Route 22 again (recorded since v4; v4 legs reached only 22% of long pairs):** replay legs with the
door memory 100% of 150 pairs (long 36/36), SPL 0.65; with the thumbnail memory 100%, SPL 0.66.

**Unrecorded ground: north Pewter City (y < 8, in no recording), `scripts/eval_explore.py`.**
Four goal tiles there (screenshots taken by the BFS walker, setup only); go_to from the Pewter south
entrance, 300 steps. Before each test, an exploration walk from the same entrance; its outdoor
frames are added to the memory while playing (`TopoMemory.extend_frames`, pixels only, with the
buttons for replay).

| Exploration walk | Memory | New nodes | Goals reached |
|---|---|---|---|
| none | thumbnail 0.5 | 0 | 0/4 |
| sticky random, 1000 / 3000 steps (never gets above y 8) | thumbnail 0.5 | 9 / 149 | 0/4 |
| frontier explorer, 500-2000 steps (PRIVILEGED stand-in for a human / Claude) | thumbnail 0.5 | 88-115 | 0/4 |
| same | thumbnail 0.5, latent x 0.1 | 62-63 | 1/4 |

Pixel-only explorers did not reach the area: novelty in imagined latents walks in and out of a door
(the world model cannot predict what is behind it), with doors blocked it leaves Pewter, with the
memory as "already seen" reference it stays on 4 tiles.

The main cause, measured: **the encoder is unstable on screens it was not trained on.** At goal
tile (28, 6) the explored frame and the goal screenshot are almost the same picture (thumbnail L2
0.18) but their latents are 11.75 apart; on recorded ground two frames on one tile are typically
0.95 apart. A key led by the thumbnail (latent x 0.1) finds 1/4 goals but breaks recorded terrain
(cross test 1/8, forest 98%, SPL 0.88 on known terrain), so the default stays latent x 1.

Conclusion: on recorded ground the legs are as good as the oracle for Haiku; on new ground they
need an encoder that is stable on new screens (more varied training data, a weaker temporal
similarity term, or a frozen pretrained encoder such as V-JEPA 2) and an explorer.

### Unseen ground: the eye test, and a memory that distrusts the latent (2026-11-25 to 12-05)

**Eye test (`scripts/eye_test.py`).** For frames with known tiles, find the nearest frame from
another moment in the encoder's space and check whether it lies on the same tile. "New" = north
Pewter (in no recording, 24 random walks), "known" = 200 recorded episodes. Tail = same-tile p99
distance / neighbour-tile p10 distance (< 1: a far-off same-tile frame is still nearer than the
neighbours; large: a heavy tail of frames whose latent jumps far away).

| Encoder | New: same tile / <= 1 tile | Known: same / <= 1 | Tail (new) |
|---|---|---|---|
| v8 (ours) | 85% / 94% | 72% / 89% | 55.5 |
| 8x8 thumbnail (pixels) | 98% / 99% | 86% / 90% | - |
| V-JEPA 2 ViT-L, frozen (`eye.py`) | 98% / 99-100% | 86% / 93-94% | 0.64 |
| retrained, time similarity 0.75 instead of 12 (`runs/jepa_s075`), epoch 2 | 90% / 99% | 83% / 93% | 3.0 |
| same, epoch 15 | 88% / 97% | 76% / 92% | 21.3 |

A better eye alone did not help. A memory keyed on V-JEPA 2 (+ thumbnail) gave a sparse graph:
cross test 2/8, north Pewter 1/4. The retrained encoder (s075) in the full round: cross 1/8, 7 grid
goals 17/21, forest 89% (SPL 0.81); Route 2, Route 22 and known terrain unchanged; north Pewter
0/4. v8 stays the encoder.

**What fixed north Pewter: let the thumbnail decide where the latent is unreliable.** Each fix
came from tracing a failing walk (`scripts/dev/diag_grow.py`, `scripts/dev/trace_pair.py`):

1. Latent cap (`LAT_CAP = 1.0`, `TopoMemory.dist`): the latent part of the key distance is capped,
   so a screen whose latent jumped (heavy tail) still matches by its thumbnail; below the cap the
   latent still ranks look-alike candidates. `GBNAV_LAT_CAP=0` turns it off.
2. Indoor vote (`extend_frames`): inside/outside changes only at a door fade, so the indoor probe is
   a majority vote per fade-to-fade stretch. Single misread frames were dropped before, among them
   the goal tile (28, 6) and its row.
3. Reverse edges for grown outdoor steps: one walk is a chain, and one blocked press (an NPC) cut it
   in two. A one-way ledge fails once and the existing check drops it.
4. Localisation candidates and goal nodes must show the same tile as the best thumbnail match
   (with the cap, neighbour tiles and look-alikes are inside the old radius and act as wormholes).
   Goal choice stays as before when the goal's plain key distance is below 2.0 (`GOAL_TRUST`): on
   repetitive Route 22 the thumbnail alone picked look-alikes 5 tiles off.
5. Goal tile never walked: a node whose screen is the goal screen shifted by 1-2 whole tiles
   (`shifted_thumb_dist`) stands in for it. A one-tile shift moves the screen by 16 pixels, so a
   neighbour tile's plain thumbnail differs as much as a look-alike place elsewhere.
6. Last steps by eye (`goal_shift`), only for such stand-in goals: the shift gives the direction
   for the last 1-2 tiles. The local JEPA planner cannot do them, it aims at the goal's latent.

Test explorer (PRIVILEGED stand-in for a human / Claude, test side only): `--policy visit` stands
on tiles (unvisited and northern first) and stays inside Pewter's 40x36 tiles. The earlier frontier
explorer counted a tile as done once it was on screen, so it never walked north Pewter; at the map
border it swung between Pewter and Route 2.

| v8, replay legs | North Pewter after 0 / 1000 / 2000 explore steps | Cross (8) | 7 places x 3 | Forest | Route 2 | Route 22 | Known terrain |
|---|---|---|---|---|---|---|---|
| before | 0/4 / 0/4 / 0/4 | 8/8 | 21/21 | 100% (0.94) | 100% (0.97) | 100% (0.65) | 100% (0.96) |
| **latent cap + fixes (default)** | 0/4 / **3/4** / **3/4** (69-76 steps) | **8/8** (27-244) | **21/21** | **100% (0.94)** | **100% (0.97)** | **100% (0.67)** | **100% (0.97)** |

The fourth goal (6, 10) lies in a corner the explorer never came near (no frame within 2 tiles).

Conclusion: the legs work on recorded ground and, after one exploration walk that stands on or next
to the goal tiles, on new ground, with the same encoder. Open: an explorer from pixels (Claude
instead of the privileged walker) and the Haiku task on new ground.
