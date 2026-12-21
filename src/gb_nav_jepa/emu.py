"""Thin PyBoy wrapper with tile-step actions, frames and RAM state.

One `step(action)` = one discrete agent action:
  press the button for `HOLD` frames, release, then wait until the walk
  animation has finished (wWalkCounter == 0) plus a short settle.
That makes one direction press == at most one tile of movement, so the
world model sees a clean (frame, action) -> next frame transition.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
from pyboy import PyBoy

from .ram import CUR_MAP, JOY_IGNORE, RamState, read_state

ACTIONS = ("up", "down", "left", "right", "a", "b", "start", "noop")
MOVE_ACTIONS = ACTIONS[:4]
DELTA = {"up": (0, -1), "down": (0, 1), "left": (-1, 0), "right": (1, 0)}

HOLD = 8  # frames the button stays down
SETTLE = 8  # frames after the animation ends
MAX_WAIT = 60  # safety cap on waiting for the step to finish
WARP_WAIT = 240  # safety cap on waiting for a warp fade


def rom_info(rom: str | Path) -> tuple[str, str]:
    data = Path(rom).read_bytes()
    title = data[0x134:0x144].split(b"\0")[0].decode("ascii", "replace")
    return title, hashlib.sha1(data).hexdigest()


class GameBoy:
    def __init__(self, rom: str | Path, window: str = "null", speed: int = 0, sound: bool = False):
        self.pyboy = PyBoy(str(rom), window=window, sound_emulated=sound)
        self.pyboy.set_emulation_speed(speed)
        self.render = window != "null"  # with a window, draw every frame (slower, for watching)
        self.wrapper = self.pyboy.game_wrapper  # GameWrapperPokemonGen1 for Red/Blue
        self.last_fade = False

    # ---- lifecycle ----------------------------------------------------------
    def start_new_game(self) -> None:
        """Skip intro + naming; ends in Red's room (reds_house_2f), playable.

        PyBoy's GameWrapperPokemonGen1.start_game counts dialogue boxes and
        only knows Blue's name lists, so it fails on Red. This is a state
        machine over the game's own screen buffer (wTileMap, 0xC3A0) instead:
        press A on a dialogue arrow, pick the first preset on a name menu,
        stop once both names are chosen and the player can move.
        """
        pb, m = self.pyboy, self.pyboy.memory

        def tile(x: int, y: int) -> int:
            return m[0xC3A0 + y * 20 + x]  # wTileMap, 20 x 18

        pb.tick(120, False, False)
        for _ in range(2000):  # title screen -> main menu
            if tile(2, 2) == 0x8D and tile(2, 4) != 0x7F and tile(3, 2) == 0x84:  # "NE" (NEW GAME)
                break
            if tile(2, 2) == 0x82:  # "C" (CONTINUE): a save file was loaded
                raise RuntimeError("save file present; move the .ram next to the ROM away")
            pb.button("start")
            pb.tick(10, False, False)
        else:
            raise RuntimeError("main menu not found")
        pb.button("a")
        pb.tick(60, False, False)

        names = 0
        for _ in range(4000):
            if tile(2, 2) == 0x8D and tile(2, 4) in (0x81, 0x91):  # NEW NAME / RED|BLUE menu
                for _ in range(30):  # menu may not take input yet: retry until cursor is on row 4
                    if tile(1, 4) == 0xED:  # "▶" next to the first preset
                        break
                    pb.button("down")
                    pb.tick(10, False, False)
                else:
                    raise RuntimeError("could not move name cursor")
                pb.button("a")
                pb.tick(30, False, False)
                names += 1
            elif tile(18, 16) == 0xEE:  # dialogue arrow
                pb.button("a")
                pb.tick(20, False, False)
            elif names >= 2 and m[0xD35E] == 0x26 and m[0xD369] > 0 and m[0xCD6B] == 0:
                # map really loaded (wCurMapWidth set; wCurMap alone is preset during the intro)
                pb.tick(60, False, False)
                if m[0xD369] > 0 and tile(18, 16) != 0xEE:
                    break
            else:
                pb.tick(5, False, False)
        else:
            raise RuntimeError(f"intro did not finish (names chosen: {names})")
        pb.tick(60, True, False)
        type(self.wrapper).__mro__[1].start_game(self.wrapper)  # PyBoyGameWrapper: mark started

    def save(self) -> bytes:
        buf = io.BytesIO()
        self.pyboy.save_state(buf)
        return buf.getvalue()

    def load(self, blob: bytes) -> None:
        self.pyboy.load_state(io.BytesIO(blob))

    def save_file(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(self.save())

    def load_file(self, path: str | Path) -> None:
        self.load(Path(path).read_bytes())

    def warp(self, map_name: str | int, settle: int = 180) -> None:
        self.wrapper.warp(map_name)
        self.pyboy.tick(settle, False, False)
        self.pyboy.tick(1, True, False)  # render, so frame() is not stale

    def close(self) -> None:
        self.pyboy.stop(save=False)

    # ---- observation --------------------------------------------------------
    def frame(self) -> np.ndarray:
        """144x160 uint8 grayscale (Game Boy has 4 shades, so lossless enough)."""
        rgba = self.pyboy.screen.ndarray
        return rgba[..., :3].mean(axis=2).astype(np.uint8)

    def frame_rgb(self) -> np.ndarray:
        return self.pyboy.screen.ndarray[..., :3].copy()

    def state(self) -> RamState:
        return read_state(self.pyboy)

    def walkable(self) -> np.ndarray:
        """9x10 grid of walkable 16x16 tiles on screen; player stands at [4, 4]."""
        return self.wrapper._get_screen_walkable_matrix()

    # ---- action -------------------------------------------------------------
    def step(self, action: str) -> int:
        """Run one discrete action. Returns the number of frames it took."""
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        frames = 0
        self.last_fade = False  # set if a black / fading screen was shown during this step (a door)
        map0 = self.pyboy.memory[CUR_MAP]
        if action != "noop":
            self.pyboy.button_press(action)
            self.pyboy.tick(HOLD, self.render, False)
            self.pyboy.button_release(action)
            frames += HOLD
        else:
            self.pyboy.tick(HOLD, self.render, False)
            frames += HOLD
        waited = 0
        while self.pyboy.memory[0xCFC5] and waited < MAX_WAIT:  # wWalkCounter
            self.pyboy.tick(1, self.render, False)
            waited += 1
        self.pyboy.tick(SETTLE, True, False)  # render the final frame
        return frames + waited + SETTLE + self._settle_warp(map0)

    def _settle_warp(self, map0: int) -> int:
        """After a door / warp: wait until the fade is over, the new coordinates are written and input
        is accepted again (else the screen is black and RAM shows the new map with the old x, y)."""
        m = self.pyboy.memory
        if m[CUR_MAP] == map0 and not m[0xD730] & 0x20 and self.frame().std() >= 5:
            return 0  # (a fade that starts and ends inside the walk is not seen here; doors always change the map)
        waited = 0

        def look():  # what the player sees while waiting
            f = self.frame().astype(np.float32)
            if f.std() < 40 or f.mean() < 50:
                self.last_fade = True
            return f

        look()
        # phase 1: the fade has started but the input lock may not be set yet
        while waited < 60 and not (m[0xD730] & 0x20 or m[JOY_IGNORE] == 0xFF):
            self.pyboy.tick(2, True, False)
            waited += 2
            look()
        # phase 2: wait until the new map is shown and input is accepted
        while waited < WARP_WAIT and (m[0xD730] & 0x20 or m[JOY_IGNORE] == 0xFF or look().std() < 5):
            self.pyboy.tick(4, True, False)
            waited += 4
        self.pyboy.tick(SETTLE, True, False)
        return waited + SETTLE
