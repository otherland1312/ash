# Design notes and known gaps

## Design notes

- One action = press 8 frames, release, wait until `wWalkCounter` is 0, settle
  8 frames. One direction press moves at most one tile, so transitions are clean.
- Frames are 144 × 160 grayscale. The overworld has no HUD, so no pixels leak
  RAM state. RAM state is privileged: training targets and evaluation only.
- PyBoy's Gen 1 wrapper gives `start_game()` (skips intro), `warp()` and the
  walkability grid. The grid is the input for the hand-written path-search
  baseline.
- Lesson carried over from an earlier V-JEPA 2 project: a compact state readout
  (probe) beats predicting the raw latent for control.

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
