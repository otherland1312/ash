"""Pokémon Red/Blue (EN) WRAM addresses and a typed state snapshot.

Addresses follow the pret/pokered disassembly (wram.asm, symbol names in
comments). They are the *privileged* information: used as auxiliary training
targets and for evaluation only, never as model input at test time.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

# --- position / map ---------------------------------------------------------
CUR_MAP = 0xD35E  # wCurMap
Y_COORD = 0xD361  # wYCoord   (tile units, 16x16 px "steps")
X_COORD = 0xD362  # wXCoord
MAP_HEIGHT = 0xD368  # wCurMapHeight (in 32x32 px blocks)
MAP_WIDTH = 0xD369  # wCurMapWidth
FACING = 0xC109  # wSpritePlayerStateData1FacingDirection: 0 down, 4 up, 8 left, 12 right
WALK_COUNTER = 0xCFC5  # wWalkCounter: >0 while a step animation is running

# --- UI / mode ----------------------------------------------------------------
FONT_LOADED = 0xCFC4  # wFontLoaded: bit 0 set while a text box or menu is open
JOY_IGNORE = 0xCD6B  # wJoyIgnore: buttons the game currently ignores (cutscenes)
IS_IN_BATTLE = 0xD057  # wIsInBattle: 0 none, 1 wild, 2 trainer, 0xFF lost

# --- party / progress ---------------------------------------------------------
PARTY_COUNT = 0xD163  # wPartyCount
PARTY1_HP = 0xD16C  # wPartyMon1HP (u16 big-endian)
PARTY1_LEVEL = 0xD18C  # wPartyMon1Level
PARTY1_MAX_HP = 0xD18D  # wPartyMon1MaxHP (u16 big-endian)
BADGES = 0xD356  # wObtainedBadges (bit field)

FACING_NAMES = {0: "down", 4: "up", 8: "left", 12: "right"}


@dataclass(frozen=True)
class RamState:
    map_id: int
    x: int
    y: int
    facing: int
    map_h: int
    map_w: int
    walking: int
    text_open: int
    joy_ignore: int
    in_battle: int
    party_count: int
    hp: int
    max_hp: int
    level: int
    badges: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    @property
    def pos(self) -> tuple[int, int, int]:
        return (self.map_id, self.x, self.y)


def _u16(mem, addr: int) -> int:
    return (mem[addr] << 8) | mem[addr + 1]


def read_state(pyboy) -> RamState:
    m = pyboy.memory
    return RamState(
        map_id=m[CUR_MAP],
        x=m[X_COORD],
        y=m[Y_COORD],
        facing=m[FACING],
        map_h=m[MAP_HEIGHT],
        map_w=m[MAP_WIDTH],
        walking=m[WALK_COUNTER],
        text_open=m[FONT_LOADED] & 1,
        joy_ignore=m[JOY_IGNORE],
        in_battle=m[IS_IN_BATTLE],
        party_count=m[PARTY_COUNT],
        hp=_u16(m, PARTY1_HP),
        max_hp=_u16(m, PARTY1_MAX_HP),
        level=m[PARTY1_LEVEL],
        badges=m[BADGES],
    )


STATE_FIELDS = list(RamState.__dataclass_fields__)
