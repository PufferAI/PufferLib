#!/usr/bin/env python3
"""Run any PufferLib 5.0 mariokart .bin policy closed-loop in live Dolphin.

Supports:
  - PufferLib 5.0 PufferNet flat fp32 .bin checkpoints (puf_align8 layout
    matching src/puffercpu.c: Linear encoder -> N x MinGRU -> Linear decoder),
    auto-detecting 312-dim discovery ({15,15,6,5}) or 248-dim base ({15,15,5,3}).
  - Three execution modes:
      lockstep : Headless dolphin-emu-nogui with dolphin_lockstep.patch.
                 100% deterministic 0-ULP frame alignment, automatic menu
                 navigation, live 48-field RAM parity check, official Dolphin
                 lap/finish times, optional .pad export & Vulkan MP4 dump.
      stock    : Unpatched stock Dolphin (GUI or nogui) via built-in
                 MemoryWatcher Unix socket + Pipes/ctrl1 FIFO. Zero Dolphin
                 patches or Wii game mods required.
      sim-check: Offline BlueShell simulation via libblueshell.so (no Dolphin)
                 to export a .pad tape and verify policy inference in <1 s.

Examples:
  # Verify a PufferLib 5.0 .bin checkpoint in lockstep Dolphin (0-ULP):
  python ocean/mariokart/dolphin/puffer_dolphin.py \\
      --weights checkpoints/mariokart/model.bin --course mg --det --mode lockstep

  # Attach to unpatched stock Dolphin GUI (user navigates to Time Trial):
  python ocean/mariokart/dolphin/puffer_dolphin.py \\
      --weights checkpoints/mariokart/model.bin --course mg --det --mode stock \\
      --dolphin-user ~/.local/share/dolphin-emu

  # Fast offline sim check + export .pad tape:
  python ocean/mariokart/dolphin/puffer_dolphin.py \\
      --weights checkpoints/mariokart/model.bin --course mg --det \\
      --mode sim-check --out-pad /tmp/puffer_rollout.pad
"""
import argparse
import ctypes as C
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# RMCE01 (NTSC-U) MemoryWatcher pointer chains (48 policy fields + RaceConfig)
# ---------------------------------------------------------------------------
OBS_FIELDS = [
    ("race_timer", "809B8F70 20"),
    ("stage", "809B8F70 28"),
    ("player_frame", "809B8F70 C 0 2C"),
    ("checkpoint_word", "809B8F70 C 0 8"),
    ("lap_word", "809B8F70 C 0 24"),
    ("race_completion", "809B8F70 C 0 C"),
    ("race_completion_max", "809B8F70 C 0 10"),
    ("lap_completion", "809B8F70 C 0 1C"),
    ("position_word", "809B8F70 C 0 20"),
    ("kcp_word", "809B8F70 C 0 28"),
    ("rmp_flags", "809B8F70 C 0 38"),
    ("input_word", "809B8F70 C 0 48 2C"),
    ("stick_x", "809B8F70 C 0 48 30"),
    ("stick_y", "809B8F70 C 0 48 34"),
    ("pos_x", "809BD110 20 0 0 8 90 4 68"),
    ("pos_y", "809BD110 20 0 0 8 90 4 6C"),
    ("pos_z", "809BD110 20 0 0 8 90 4 70"),
    ("vel_x", "809BD110 20 0 0 8 90 4 D4"),
    ("vel_y", "809BD110 20 0 0 8 90 4 D8"),
    ("vel_z", "809BD110 20 0 0 8 90 4 DC"),
    ("rot_x", "809BD110 20 0 0 8 90 4 100"),
    ("rot_y", "809BD110 20 0 0 8 90 4 104"),
    ("rot_z", "809BD110 20 0 0 8 90 4 108"),
    ("rot_w", "809BD110 20 0 0 8 90 4 10C"),
    ("speed", "809BD110 20 0 0 28 20"),
    ("soft_speed_limit", "809BD110 20 0 0 28 18"),
    ("dir_x", "809BD110 20 0 0 28 5C"),
    ("dir_y", "809BD110 20 0 0 28 60"),
    ("dir_z", "809BD110 20 0 0 28 64"),
    ("outside_drift_angle", "809BD110 20 0 0 28 9C"),
    ("speed_ratio_capped", "809BD110 20 0 0 28 B0"),
    ("kcl_speed_factor", "809BD110 20 0 0 28 B8"),
    ("hop_stick_x", "809BD110 20 0 0 28 CC"),
    ("hop_frame", "809BD110 20 0 0 28 D0"),
    ("drift_word", "809BD110 20 0 0 28 FC"),
    ("smt_word", "809BD110 20 0 0 28 100"),
    ("boost_mt_word", "809BD110 20 0 0 28 10C"),
    ("boost_mushroom_word", "809BD110 20 0 0 28 110"),
    ("boost_trick_word", "809BD110 20 0 0 28 114"),
    ("boost_types_word", "809BD110 20 0 0 28 118"),
    ("ground_flags", "809BD110 20 0 0 4 4"),
    ("state1", "809BD110 20 0 0 4 8"),
    ("state2", "809BD110 20 0 0 4 C"),
    ("state3", "809BD110 20 0 0 4 10"),
    ("airtime", "809BD110 20 0 0 4 1C"),
    ("start_boost_charge", "809BD110 20 0 0 4 9C"),
    ("item_id", "809BEE20 14 8C"),
    ("item_count", "809BEE20 14 90"),
]

EXTRA_FIELDS = [
    ("rc_vehicle", "809B8F68 30"),
    ("rc_character", "809B8F68 34"),
    ("fin_w1", "809B8F70 C 0 40 4"),
    ("fin_w2", "809B8F70 C 0 40 8"),
    ("lap1_w1", "809B8F70 C 0 3C 4"),
    ("lap1_w2", "809B8F70 C 0 3C 8"),
    ("lap2_w1", "809B8F70 C 0 3C 10"),
    ("lap2_w2", "809B8F70 C 0 3C 14"),
    ("lap3_w1", "809B8F70 C 0 3C 1C"),
    ("lap3_w2", "809B8F70 C 0 3C 20"),
    ("rc_course", "809B8F68 B68"),
    ("rc_engine", "809B8F68 B6C"),
    ("rc_mode", "809B8F68 B70"),
]

ALL_FIELDS = OBS_FIELDS + EXTRA_FIELDS
N_OBS_RAW = len(OBS_FIELDS)
FIELD_IDX = {name: i for i, (name, _) in enumerate(ALL_FIELDS)}

# Exact physics-relevant bitmasks for KartState bitfield0..3 from BlueShell
# verify.c --physics-mask (ignores cosmetic SFX/camera/particle-only bits).
STATE_PHYSICS_MASK = {
    FIELD_IDX["ground_flags"]: 0xFFDDFFFF,
    FIELD_IDX["state1"]: 0x5AC7FEFB,
    FIELD_IDX["state2"]: 0x00F17AF0,
    FIELD_IDX["state3"]: 0x00000BFA,
}

# ---------------------------------------------------------------------------
# Courses, characters, vehicles, and exact GC PAD tables (from mkw_pad.h)
# ---------------------------------------------------------------------------
COURSES = [
    ("beginner_course", 0x08, "lc luigi_circuit"),
    ("farm_course", 0x01, "mmm moo_moo_meadows"),
    ("kinoko_course", 0x02, "mg mushroom_gorge"),
    ("factory_course", 0x04, "tf toads_factory"),
    ("castle_course", 0x00, "mc mario_circuit"),
    ("shopping_course", 0x05, "cm coconut_mall"),
    ("boardcross_course", 0x06, "dks dk_summit"),
    ("truck_course", 0x07, "wgm warios_gold_mine"),
    ("senior_course", 0x09, "dc daisy_circuit"),
    ("water_course", 0x0F, "kc koopa_cape"),
    ("treehouse_course", 0x0B, "mt maple_treeway"),
    ("volcano_course", 0x03, "gv grumble_volcano"),
    ("desert_course", 0x0E, "ddr dry_dry_ruins"),
    ("ridgehighway_course", 0x0A, "mh moonview_highway"),
    ("koopa_course", 0x0C, "bc bowsers_castle"),
    ("rainbow_course", 0x0D, "rr rainbow_road"),
    ("old_peach_gc", 0x10, "rpb gcn_peach_beach"),
    ("old_falls_ds", 0x14, "ryf ds_yoshi_falls"),
    ("old_obake_sfc", 0x19, "rgv2 snes_ghost_valley_2"),
    ("old_mario_64", 0x1A, "rmr n64_mario_raceway"),
    ("old_sherbet_64", 0x1B, "rsl n64_sherbet_land"),
    ("old_heyho_gba", 0x1F, "rsgb gba_shy_guy_beach"),
    ("old_town_ds", 0x17, "rds ds_delfino_square"),
    ("old_waluigi_gc", 0x12, "rws gcn_waluigi_stadium"),
    ("old_desert_ds", 0x15, "rdh ds_desert_hills"),
    ("old_koopa_gba", 0x1E, "rbc3 gba_bowser_castle_3"),
    ("old_donkey_64", 0x1D, "rdkjp n64_dks_jungle_parkway"),
    ("old_mario_gc", 0x11, "rmc gcn_mario_circuit"),
    ("old_mario_sfc", 0x18, "rmc3 snes_mario_circuit_3"),
    ("old_garden_ds", 0x16, "rpg ds_peach_gardens"),
    ("old_donkey_gc", 0x13, "rdkm gcn_dk_mountain"),
    ("old_koopa_64", 0x1C, "rbc n64_bowsers_castle"),
]

CHARACTERS = {
    0: ("mario", ""),
    7: ("luigi", "RIGHT"),
    16: ("peach", "RIGHT RIGHT"),
    15: ("daisy", "RIGHT RIGHT RIGHT"),
    10: ("yoshi", "DOWN"),
    17: ("birdo", "RIGHT DOWN"),
    18: ("diddy_kong", "RIGHT RIGHT DOWN"),
    20: ("bowser_jr", "RIGHT RIGHT RIGHT DOWN"),
    11: ("wario", "DOWN DOWN"),
    2: ("waluigi", "RIGHT DOWN DOWN"),
    9: ("donkey_kong", "RIGHT RIGHT DOWN DOWN"),
    3: ("bowser", "RIGHT RIGHT RIGHT DOWN DOWN"),
    19: ("king_boo", "DOWN DOWN DOWN"),
    23: ("rosalina", "RIGHT DOWN DOWN DOWN"),
    22: ("funky_kong", "RIGHT RIGHT DOWN DOWN DOWN"),
    21: ("dry_bowser", "RIGHT RIGHT RIGHT DOWN DOWN DOWN"),
    6: ("baby_mario", "DOWN DOWN DOWN DOWN"),
    12: ("baby_luigi", "RIGHT DOWN DOWN DOWN DOWN"),
    1: ("baby_peach", "RIGHT RIGHT DOWN DOWN DOWN DOWN DOWN"),
    4: ("baby_daisy", "RIGHT RIGHT RIGHT DOWN DOWN DOWN DOWN DOWN"),
    8: ("toad", "UP"),
    13: ("toadette", "UP RIGHT"),
    14: ("koopa_troopa", "UP RIGHT RIGHT"),
    5: ("dry_bones", "LEFT UP"),
}

CHAR_WEIGHT = {
    c: w
    for w, cs in enumerate(
        (
            [6, 1, 12, 4, 8, 13, 14, 5],
            [0, 7, 16, 15, 10, 17, 18, 20],
            [11, 2, 9, 3, 19, 23, 22, 21],
        )
    )
    for c in cs
}

VEHICLES = [
    "standard_kart_s", "standard_kart_m", "standard_kart_l", "booster_seat",
    "classic_dragster", "offroader", "mini_beast", "wild_wing", "flame_flyer",
    "cheep_charger", "super_blooper", "piranha_prowler", "tiny_titan",
    "daytripper", "jetsetter", "blue_falcon", "sprinter", "honeycoupe",
    "standard_bike_s", "standard_bike_m", "standard_bike_l", "bullet_bike",
    "mach_bike", "flame_runner", "bit_bike", "sugarscoot", "wario_bike",
    "quacker", "zip_zip", "shooting_star", "magikruiser", "sneakster", "spear",
    "jet_bubble", "dolphin_dasher", "phantom",
]

MKW_STICK_S8 = [
    [(-101,-63),(-101,-63),(-101,-63),(-101,-63),(-101,-52),(-101,-37),(-103,-23),(-127,  0),(-101, 37),(-101, 52),(-101, 63),(-101, 63),(-101, 63),(-101, 63),(-101, 63)],
    [( -97,-90),( -97,-90),( -97,-90),(-103,-68),( -64,-37),( -64,-28),( -68,-16),( -64,  0),( -64, 28),( -64, 37),(-103, 68),( -97, 90),( -97, 90),( -97, 90),( -97, 90)],
    [( -82,-105),( -82,-105),( -97,-96),( -55,-46),( -55,-37),( -55,-28),( -59,-16),( -55,  0),( -55, 28),( -55, 37),( -55, 46),( -96, 96),( -83,103),( -83,103),( -83,103)],
    [( -59,-105),( -72,-99),( -46,-55),( -46,-46),( -46,-37),( -46,-28),( -50,-16),( -46,  0),( -46, 28),( -46, 37),( -46, 46),( -46, 55),( -73, 97),( -59,104),( -59,104)],
    [( -47,-106),( -37,-64),( -37,-55),( -37,-46),( -37,-37),( -37,-28),( -41,-16),( -37,  0),( -37, 28),( -37, 37),( -37, 46),( -37, 55),( -37, 64),( -45,107),( -45,107)],
    [( -31,-107),( -28,-64),( -28,-55),( -28,-46),( -28,-37),( -28,-28),( -32,-16),( -28,  0),( -28, 28),( -28, 37),( -28, 46),( -28, 55),( -28, 64),( -33,106),( -27, 87)],
    [( -21,-105),( -23,-61),( -23,-52),( -23,-43),( -23,-34),( -23,-25),( -19,-20),( -19,  0),( -23, 25),( -23, 34),( -23, 43),( -23, 52),( -23, 61),( -20, 73),( -26,102)],
    [(   0,-127),(   0,-64),(   0,-55),(   0,-46),(   0,-37),(   0,-28),(   0,-19),(   0,  0),(   0, 28),(   0, 37),(   0, 46),(   0, 55),(   0, 64),(   0, 73),(   0,127)],
    [(  37,-101),(  28,-64),(  28,-55),(  28,-46),(  28,-37),(  28,-28),(  25,-23),(  28,  0),(  28, 28),(  28, 37),(  28, 46),(  28, 55),(  28, 64),(  36,103),(  26, 88)],
    [(  52,-101),(  37,-64),(  37,-55),(  37,-46),(  37,-37),(  37,-28),(  34,-23),(  37,  0),(  37, 28),(  37, 37),(  37, 46),(  37, 55),(  37, 64),(  53, 99),(  53, 99)],
    [(  63,-101),(  68,-103),(  46,-55),(  46,-46),(  46,-37),(  46,-28),(  43,-23),(  46,  0),(  46, 28),(  46, 37),(  46, 46),(  46, 55),(  67,103),(  63,100),(  63,100)],
    [(  90, -97),(  90, -97),(  96, -96),(  55,-46),(  55,-37),(  55,-28),(  52,-23),(  55,  0),(  55, 28),(  55, 37),(  55, 46),(  96, 95),(  88, 98),(  88, 98),(  88, 98)],
    [( 103, -83),( 103, -83),( 103, -83),(  97,-73),(  64,-37),(  64,-28),(  61,-23),(  64,  0),(  64, 28),(  64, 37),(  97, 73),( 103, 83),( 103, 83),( 103, 83),( 103, 83)],
    [( 104, -59),( 104, -59),( 104, -59),( 104,-59),( 107,-45),( 106,-33),(  73,-20),(  73,  0),( 106, 33),( 107, 45),( 104, 59),( 104, 59),( 104, 59),( 104, 59),( 104, 59)],
    [(  87, -27),(  87, -27),(  87, -27),(  87,-27),(  87,-27),(  87,-27),( 102,-26),( 127,  0),(  87, 27),(  87, 27),(  87, 27),(  87, 27),(  87, 27),(  87, 27),(  87, 27)],
]
MKW_FACTORED_BTN = (0x0000, 0x0100, 0x0020, 0x0120, 0x0140, 0x0160)
MKW_FACTORED_TRK = (0x0000, 0x0008, 0x0004, 0x0001, 0x0002)

BTN_A, BTN_B, BTN_R, BTN_L = 0x0100, 0x0200, 0x0020, 0x0040
BTN_UP, BTN_DOWN, BTN_LEFT, BTN_RIGHT = 0x0008, 0x0004, 0x0001, 0x0002
PIPE_BTNS = [
    (0x0100, "A"), (0x0200, "B"), (0x0020, "R"), (0x0040, "L"),
    (0x0008, "D_UP"), (0x0004, "D_DOWN"), (0x0002, "D_RIGHT"), (0x0001, "D_LEFT"),
]
RKSYS_REL = "title/00010004/524d4345/data/rksys.dat"


def course_lookup(key):
    k = str(key).strip().lower()
    if k.endswith(".szs"):
        k = k[:-4]
    for i, (szs, cid, aliases) in enumerate(COURSES):
        if k in (szs, str(cid), f"0x{cid:02x}") or k in aliases.split():
            return {"szs": szs, "id": cid, "cup": i // 4, "track": i % 4}
    raise KeyError(f"unknown course {key!r}")


def char_lookup(key):
    k = str(key).strip().lower()
    for cid, (name, _) in CHARACTERS.items():
        if k in (str(cid), name, name.split("_")[0]):
            return cid
    raise KeyError(f"unknown character {key!r}")


def vehicle_lookup(key):
    k = str(key).strip().lower()
    if k.isdigit() and int(k) < len(VEHICLES):
        return int(k)
    if k in VEHICLES:
        return VEHICLES.index(k)
    raise KeyError(f"unknown vehicle {key!r}")


def action_to_pad(ax, ay, ab, at):
    ax = max(0, min(14, int(ax)))
    ay = max(0, min(14, int(ay)))
    ab = max(0, min(len(MKW_FACTORED_BTN) - 1, int(ab)))
    at = max(0, min(len(MKW_FACTORED_TRK) - 1, int(at)))
    btn = MKW_FACTORED_BTN[ab] | MKW_FACTORED_TRK[at]
    sx, sy = MKW_STICK_S8[ax][ay]
    return btn, sx, sy


def stick_pipe(s):
    return 0.5 + float(s) / 254.0


def fmt_time(w1, w2):
    return f"{(w1 >> 16) & 0xFFFF}'{(w1 >> 8) & 0xFF:02d}\"{w2 >> 16:03d}"


def read_pad_tape(path):
    meta, pads = {}, {}
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                for tok in s[1:].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        meta[k.strip().lower()] = v.strip()
                continue
            parts = s.split()
            if len(parts) >= 4:
                pads[int(parts[0])] = (int(parts[1], 16), int(parts[2]), int(parts[3]))
    return meta, pads


def write_pad_tape(path, meta, pads):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write("# " + " ".join(f"{k}={v}" for k, v in meta.items()) + "\n")
        for k in sorted(pads):
            b, sx, sy = pads[k]
            f.write(f"{k} {b:04x} {sx} {sy}\n")


# ---------------------------------------------------------------------------
# PufferLib 5.0 PufferNet CPU inference (exact match to src/puffercpu.c)
# ---------------------------------------------------------------------------
def _align8(n):
    return (n + 7) & ~7


def puffernet_weight_count(obs_dim, hidden, layers, act_sizes):
    atn_sum = sum(act_sizes)
    n = 0
    n = _align8(n + hidden * obs_dim)
    n = _align8(n + (atn_sum + 1) * hidden)
    for _ in range(layers):
        n = _align8(n + 3 * hidden * hidden)
    return n


def infer_puffernet_spec(n_floats, obs_dim=None, hidden=None, layers=None):
    obs_candidates = [
        (312, (15, 15, 6, 5)),
        (248, (15, 15, 5, 3)),
        (248, (15, 15, 6, 3)),
        (248, (15, 15, 6, 5)),
    ]
    if obs_dim is not None:
        obs_candidates = [c for c in obs_candidates if c[0] == obs_dim]
    hiddens = [hidden] if hidden else [128, 256, 64, 192, 96, 384, 512, 32]
    layer_cs = [layers] if layers else [2, 1, 3, 4]
    matches = []
    for od, heads in obs_candidates:
        for h in hiddens:
            for nl in layer_cs:
                if puffernet_weight_count(od, h, nl, heads) == n_floats:
                    matches.append((od, h, nl, heads))
    if not matches:
        raise ValueError(
            f"Cannot infer PufferNet shape for {n_floats} floats "
            f"(obs_dim={obs_dim}, hidden={hidden}, layers={layers})."
        )
    return matches[0]


def _sigmoid(x):
    return (1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))).astype(np.float32)


class PufferNetPolicy:
    """Bit-faithful Python/NumPy mirror of PufferLib 5.0 src/puffercpu.c PufferNet."""

    def __init__(self, weights_path, obs_dim=None, hidden=None, layers=None):
        raw = np.fromfile(weights_path, dtype="<f4")
        if raw.size == 0 or not np.isfinite(raw).all():
            raise ValueError(f"{weights_path}: empty or non-finite weights")
        od, h, nl, heads = infer_puffernet_spec(raw.size, obs_dim, hidden, layers)
        self.obs_dim = od
        self.hidden = h
        self.num_layers = nl
        self.heads = heads
        self.n_floats = int(raw.size)

        idx = 0
        enc_n = h * od
        self.encoder = raw[idx : idx + enc_n].reshape(h, od).copy()
        idx = _align8(idx + enc_n)

        dec_rows = sum(heads) + 1
        dec_n = dec_rows * h
        self.decoder = raw[idx : idx + dec_n].reshape(dec_rows, h).copy()
        idx = _align8(idx + dec_n)

        self.mingru = []
        for _ in range(nl):
            mg_n = 3 * h * h
            self.mingru.append(raw[idx : idx + mg_n].reshape(3 * h, h).copy())
            idx = _align8(idx + mg_n)
        assert idx == raw.size

        self.split_pts = np.cumsum(heads)[:-1]
        self.state = np.zeros((nl, h), dtype=np.float32)

    def reset(self):
        self.state.fill(0.0)

    def step(self, obs, rng, deterministic=True):
        x = (self.encoder @ obs.astype(np.float32, copy=False)).astype(np.float32)
        h = self.hidden
        for l_idx, proj in enumerate(self.mingru):
            cb = (proj @ x).astype(np.float32)
            cand = cb[:h]
            gate = cb[h : 2 * h]
            hw = cb[2 * h :]
            gate_s = _sigmoid(gate)
            h_tilde = np.where(cand >= 0.0, cand + 0.5, _sigmoid(cand)).astype(np.float32)
            s = self.state[l_idx]
            mg_out = (s + gate_s * (h_tilde - s)).astype(np.float32)
            hw_s = _sigmoid(hw)
            x = (hw_s * mg_out + (1.0 - hw_s) * x).astype(np.float32)
            self.state[l_idx] = mg_out
        logits = (self.decoder @ x)[:-1]
        acts = []
        for head_logits in np.split(logits, self.split_pts):
            if deterministic:
                acts.append(int(np.argmax(head_logits)))
            else:
                z = head_logits.astype(np.float64) - float(head_logits.max())
                p = np.exp(z)
                p /= p.sum()
                acts.append(int(rng.choice(len(p), p=p)))
        return acts


# ---------------------------------------------------------------------------
# Live observation bridge via libblueshell.so (248-dim RAM & 312-dim discover)
# ---------------------------------------------------------------------------
class BlueShellBridge:
    def __init__(self, lib_path, disc_dir, course_id, course_szs, driver, vehicle, auto_drift, obs_dim):
        self.lib = L = C.CDLL(str(lib_path))
        self.obs_dim = obs_dim
        self.disc_dir = str(disc_dir)
        self.course_id = course_id
        self.course_szs = course_szs

        L.mkw_sim_sizeof_course.restype = C.c_size_t
        L.mkw_sim_sizeof_param.restype = C.c_size_t
        L.mkw_sim_sizeof_kart.restype = C.c_size_t
        L.mkw_sim_load_course_wrap.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
        L.mkw_sim_load_course_wrap.restype = C.c_int
        L.mkw_sim_free_course_wrap.argtypes = [C.c_void_p]
        L.mkw_sim_load_param_wrap.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32, C.c_uint32, C.c_uint32]
        L.mkw_sim_load_param_wrap.restype = C.c_int
        L.mkw_sim_init_kart_wrap.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        L.mkw_sim_step_and_export.argtypes = [C.c_void_p, C.c_void_p, C.c_uint16, C.c_int8, C.c_int8, C.c_void_p]
        L.mkw_sim_export_raw_wrap.argtypes = [C.c_void_p, C.c_void_p]

        self.course_buf = C.create_string_buffer(L.mkw_sim_sizeof_course())
        self.param_buf = C.create_string_buffer(L.mkw_sim_sizeof_param())
        self.kart_buf = C.create_string_buffer(L.mkw_sim_sizeof_kart())
        szs_rel = f"Race/Course/{course_szs}.szs"
        if L.mkw_sim_load_course_wrap(self.course_buf, self.disc_dir.encode(), szs_rel.encode()) != 0:
            raise RuntimeError(f"Failed to load course {self.disc_dir}/{szs_rel}")
        if L.mkw_sim_load_param_wrap(self.param_buf, self.disc_dir.encode(), driver, vehicle, auto_drift) != 0:
            raise RuntimeError(f"Failed to load driver={driver} vehicle={vehicle} from {self.disc_dir}")
        L.mkw_sim_init_kart_wrap(self.kart_buf, self.course_buf, self.param_buf)

        self.raw_sim = np.zeros(N_OBS_RAW, dtype=np.uint32)
        L.mkw_sim_export_raw_wrap(self.kart_buf, self.raw_sim.ctypes.data)
        # Advance past pre-countdown intro (stage 0, ~172 frames) so raw_sim
        # aligns with race_timer=0 (stage 1), matching Dolphin and .pad/.rkg indexing.
        while int(self.raw_sim[FIELD_IDX["stage"]]) == 0:
            self.step_sim(0, 0, 0)

        self.lo_ctx = None
        self.track_buf = None
        if obs_dim == 312:
            if not hasattr(L, "mkwlo_discover_obs"):
                raise RuntimeError(
                    f"{lib_path} lacks mkwlo_discover_obs (needed for 312-dim checkpoint). "
                    "Build libblueshell.so from a BlueShell checkout with mkw_discover_obs.c."
                )
            L.mkw_discover_init.argtypes = [C.c_void_p, C.c_void_p]
            L.mkw_discover_init.restype = C.c_int
            L.mkwlo_discover_obs.argtypes = [
                C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_int, C.c_void_p,
            ]
            self.track_buf = C.create_string_buffer(65536)
            if L.mkw_discover_init(self.track_buf, self.course_buf) != 0:
                raise RuntimeError("mkw_discover_init failed")
        else:
            L.mkwlo_open.argtypes = [C.c_char_p, C.c_int, C.c_int]
            L.mkwlo_open.restype = C.c_void_p
            L.mkwlo_close.argtypes = [C.c_void_p]
            L.mkwlo_obs_batch.argtypes = [
                C.c_void_p, C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p,
            ]
            self.lo_ctx = L.mkwlo_open(self.disc_dir.encode(), course_id, 1)
            if not self.lo_ctx:
                raise RuntimeError(f"mkwlo_open failed for course_id={course_id}")

        self.out_obs = np.zeros(obs_dim, dtype=np.float32)
        self.raws_1 = np.zeros((1, N_OBS_RAW), dtype=np.uint32)
        self.mir_1 = np.zeros(1, dtype=np.int32)
        self.hp_1 = np.zeros(1, dtype=np.int32)
        self.pa_1 = np.zeros((1, 4), dtype=np.int32)

    def obs_from_live(self, live_vals_48, has_prev, prev_act, buttons, tricks):
        if self.obs_dim == 312:
            self.pa_1[0] = prev_act if prev_act is not None else (0, 0, 0, 0)
            self.lib.mkwlo_discover_obs(
                self.track_buf, self.kart_buf, 1 if has_prev else 0,
                self.pa_1.ctypes.data, buttons, tricks, self.out_obs.ctypes.data,
            )
            return self.out_obs
        for i in range(N_OBS_RAW):
            self.raws_1[0, i] = int(live_vals_48[i]) & 0xFFFFFFFF
        self.hp_1[0] = 1 if has_prev else 0
        self.pa_1[0] = prev_act if prev_act is not None else (0, 0, 0, 0)
        self.lib.mkwlo_obs_batch(
            self.lo_ctx, self.raws_1.ctypes.data, 1, self.mir_1.ctypes.data,
            self.hp_1.ctypes.data, self.pa_1.ctypes.data, self.out_obs.ctypes.data,
        )
        return self.out_obs

    def step_sim(self, btn, sx, sy):
        self.lib.mkw_sim_step_and_export(
            self.kart_buf, self.course_buf, int(btn), int(sx), int(sy), self.raw_sim.ctypes.data
        )
        return self.raw_sim

    def close(self):
        if self.lo_ctx:
            self.lib.mkwlo_close(self.lo_ctx)
            self.lo_ctx = None
        self.lib.mkw_sim_free_course_wrap(self.course_buf)


# ---------------------------------------------------------------------------
# Direct Dolphin menu schedule (zero boot_pgo4 dependency)
# ---------------------------------------------------------------------------
def _page(lines, t_a, moves):
    t = t_a - 24 * (len(moves) + 1)
    for m in moves:
        lines.append((t, 3, m))
        t += 24
    lines.append((t_a, 3, "A"))


def build_tt_menu_schedule(course, driver, vehicle, auto_drift):
    if vehicle % 3 != CHAR_WEIGHT[driver]:
        raise ValueError(f"vehicle {VEHICLES[vehicle]} does not match {CHARACTERS[driver][0]}'s weight class")
    route = [(1, 3, "A"), (240, 3, "A"), (360, 3, "A"), (480, 3, "A"), (780, 3, "DOWN"), (900, 3, "A")]
    _page(route, 1200, CHARACTERS[driver][1].split())
    _page(route, 1500, ["RIGHT"] * (vehicle // 18) + ["DOWN"] * ((vehicle % 18) // 3))
    _page(route, 1800, ["DOWN"] if auto_drift else [])
    _page(route, 2200, ["RIGHT"] * (course["cup"] % 4) + ["DOWN"] * (course["cup"] // 4))
    _page(route, 2500, ["DOWN"] * course["track"])
    route += [(2860, 3, "DOWN"), (2980, 3, "DOWN"), (3100, 3, "A"), (3460, 3, "A")]

    btn_map = {"A": BTN_A, "B": BTN_B, "UP": BTN_UP, "DOWN": BTN_DOWN, "LEFT": BTN_LEFT, "RIGHT": BTN_RIGHT}
    startup = {1: 980, 240: 1100, 360: 1500, 480: 1850}
    sched = [(620, BTN_A), (623, 0), (860, BTN_A), (863, 0)]
    for t, dur, name in route:
        start = startup.get(t, t + 1400)
        sched.extend([(start, btn_map[name]), (start + dur, 0)])
    return sched


def build_unlocked_rksys(save_unlock_dir):
    p = Path(save_unlock_dir) / RKSYS_REL
    d = bytearray(p.read_bytes())
    for o in range(0x30, 0x3A):
        d[0x08 + o] = 0xFF
    struct.pack_into(">I", d, 0x27FFC, zlib.crc32(bytes(d[:0x27FFC])))
    return bytes(d)


# ---------------------------------------------------------------------------
# Dolphin IPC (lockstep patched OR stock unpatched MemoryWatcher + Pipes/ctrl1)
# ---------------------------------------------------------------------------
class DolphinIPC:
    def __init__(self, user_dir, lockstep_fifo=None, sock_timeout=180.0):
        self.user_dir = Path(user_dir)
        self.mw_dir = self.user_dir / "MemoryWatcher"
        self.pipe_dir = self.user_dir / "Pipes"
        self.mw_dir.mkdir(parents=True, exist_ok=True)
        self.pipe_dir.mkdir(parents=True, exist_ok=True)

        chains = [" ".join(c.upper().split()) for _, c in ALL_FIELDS]
        (self.mw_dir / "Locations.txt").write_text("\n".join(chains) + "\n")

        self.sock_path = self.mw_dir / "MemoryWatcher"
        if self.sock_path.exists():
            self.sock_path.unlink()
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.bind(str(self.sock_path))
        self.sock.settimeout(sock_timeout)

        self.pipe_path = self.pipe_dir / "ctrl1"
        if not self.pipe_path.exists():
            os.mkfifo(self.pipe_path)
        self.lock_path = Path(lockstep_fifo) if lockstep_fifo else None
        if self.lock_path is not None and not self.lock_path.exists():
            os.mkfifo(self.lock_path)

        self.addr_idx = {ch: i for i, ch in enumerate(chains)}
        self.vals = [0] * len(chains)
        self.pipe_fd = None
        self.lock_fd = None
        self.pad_state = (0, 0, 0)
        self.field_count = 0

    def recv(self):
        msg = self.sock.recv(1 << 16).decode("ascii", "replace").rstrip("\x00")
        lines = msg.split("\n")
        for k in range(0, len(lines) - 1, 2):
            idx = self.addr_idx.get(lines[k].strip().upper())
            if idx is not None:
                self.vals[idx] = int(lines[k + 1], 16)
        self.field_count += 1
        return self.vals

    def _ensure_open(self):
        if self.pipe_fd is None:
            for _ in range(600):
                try:
                    self.pipe_fd = os.open(self.pipe_path, os.O_WRONLY | os.O_NONBLOCK)
                    break
                except OSError:
                    time.sleep(0.05)
            else:
                raise RuntimeError(f"Dolphin never opened GC pipe {self.pipe_path}")
        if self.lock_path is not None and self.lock_fd is None:
            self.lock_fd = os.open(self.lock_path, os.O_WRONLY)

    def send_pad(self, buttons, sx=0, sy=0):
        self._ensure_open()
        b0, x0, y0 = self.pad_state
        cmds = []
        for mask, name in PIPE_BTNS:
            if (buttons ^ b0) & mask:
                cmds.append(("PRESS " if (buttons & mask) else "RELEASE ") + name)
        if (sx, sy) != (x0, y0):
            cmds.append(f"SET MAIN {stick_pipe(sx):.6f} {stick_pipe(sy):.6f}")
        if cmds:
            os.write(self.pipe_fd, ("\n".join(cmds) + "\n").encode("ascii"))
        self.pad_state = (buttons, sx, sy)
        if self.lock_fd is not None:
            os.write(self.lock_fd, b"g")

    def close(self):
        for fd in (self.lock_fd, self.pipe_fd):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.sock.close()


class FieldFilter:
    """Keep last valid frame when a field end lands on a transient null pointer."""

    def __init__(self):
        self.good = None

    def __call__(self, vals):
        if vals[1] <= 4 and (self.good is None or vals[1] >= self.good[1] or vals[1] == 0):
            self.good = list(vals)
        return self.good if self.good is not None else vals


# ---------------------------------------------------------------------------
# Discovery helpers for paths
# ---------------------------------------------------------------------------
def resolve_blueshell_lib(explicit_lib, blueshell_dir):
    if explicit_lib:
        return Path(explicit_lib)
    candidates = []
    if blueshell_dir:
        candidates.append(Path(blueshell_dir) / "out/lib/libblueshell.so")
    repo_root = Path(__file__).resolve().parents[3]
    candidates.extend([
        repo_root / "vendor/blueshell/out/lib/libblueshell.so",
        Path.home() / "dev/blueshell-wt/move37-stack/out/lib/libblueshell.so",
        Path.home() / "dev/blueshell/out/lib/libblueshell.so",
    ])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "libblueshell.so not found. Pass --lib or set BLUESHELL_DIR after building ./build.sh mariokart."
    )


def run_sim_check(args, policy, bridge, course, driver, vehicle, auto_drift, prefix_pads):
    rng = np.random.default_rng(args.seed)
    policy.reset()
    recorded = {}
    has_prev = False
    prev_act = [0, 0, 0, 0]
    lap_frames = {}
    t0 = time.monotonic()

    for f in range(args.max_frames):
        raw = bridge.raw_sim
        if f < args.start_frame:
            pad = prefix_pads.get(f, (0, 0, 0))
        else:
            obs = bridge.obs_from_live(
                raw, has_prev, prev_act, policy.heads[2], policy.heads[3]
            )
            act = policy.step(obs, rng, deterministic=args.det)
            pad = action_to_pad(*act)
            prev_act = act
            has_prev = True
        recorded[f] = pad
        raw = bridge.step_sim(*pad)
        cur_lap = int(raw[FIELD_IDX["lap_word"]] >> 16)
        if cur_lap >= 2 and cur_lap not in lap_frames:
            lap_frames[cur_lap] = f + 1
            if args.exit_lap and cur_lap >= args.exit_lap:
                break
        if int(raw[FIELD_IDX["stage"]]) >= 3:
            break

    elapsed = time.monotonic() - t0
    final_raw = bridge.raw_sim
    comp = struct.unpack("<f", struct.pack("<I", int(final_raw[FIELD_IDX["race_completion"]])))[0]
    print(
        f"[sim-check] frames={len(recorded)} course={course['szs']} obs_dim={policy.obs_dim} "
        f"completion={comp:.4f} lap_frames={lap_frames} elapsed={elapsed:.2f}s"
    )
    if args.out_pad:
        meta = {
            "course": course["szs"],
            "driver": driver,
            "vehicle": vehicle,
            "drift": auto_drift,
            "weights": Path(args.weights).name,
            "obs_dim": policy.obs_dim,
        }
        write_pad_tape(args.out_pad, meta, recorded)
        print(f"[sim-check] wrote {args.out_pad} ({len(recorded)} frames)")


def run_dolphin(args, policy, bridge, course, driver, vehicle, auto_drift, prefix_pads):
    rng = np.random.default_rng(args.seed)
    policy.reset()
    recorded = {}
    has_prev = False
    prev_act = [0, 0, 0, 0]
    exact_frames = 0
    raw_exact_frames = 0
    total_frames = 0
    first_div = None
    lap_frames = {}
    t0 = time.monotonic()

    if args.mode == "stock":
        user_dir = Path(args.dolphin_user).expanduser()
        ipc = DolphinIPC(user_dir, lockstep_fifo=None, sock_timeout=args.timeout)
        print(
            f"[stock] Ready on {user_dir}/MemoryWatcher/MemoryWatcher and {user_dir}/Pipes/ctrl1.\n"
            f"[stock] Make sure GCPadNew.ini maps GCPad1 to Pipe/0/ctrl1 (see ocean/mariokart/dolphin/GCPadNew.ini),\n"
            f"[stock] then launch stock Dolphin and enter Solo Time Trial on {course['szs']}."
        )
        proc = None
        tmp_ctx = None
        sched = []
    else:
        dolphin_bin = args.dolphin_bin or os.environ.get("MKW_DOLPHIN_BIN")
        wbfs = args.wbfs or os.environ.get("MKW_WBFS")
        template_dir = args.template_dir or os.environ.get("MKW_TEMPLATE_DIR")
        save_unlock = args.save_unlock or os.environ.get("MKW_SAVE_UNLOCK")
        for name, val in (
            ("--dolphin-bin / MKW_DOLPHIN_BIN", dolphin_bin),
            ("--wbfs / MKW_WBFS", wbfs),
            ("--template-dir / MKW_TEMPLATE_DIR", template_dir),
            ("--save-unlock / MKW_SAVE_UNLOCK", save_unlock),
        ):
            if not val:
                raise SystemExit(f"Missing {name} for --mode lockstep")

        tmp_ctx = tempfile.TemporaryDirectory(prefix="puffer-mkw-dol-")
        run_root = Path(tmp_ctx.name)
        user_dir = run_root / "user"
        shutil.copytree(template_dir, user_dir)
        # Ensure GCPad1 uses Pipe/0/ctrl1
        gcpad_src = Path(__file__).with_name("GCPadNew.ini")
        if gcpad_src.exists():
            shutil.copy2(gcpad_src, user_dir / "Config/GCPadNew.ini")
        save_path = user_dir / "Wii" / RKSYS_REL
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_bytes(build_unlocked_rksys(save_unlock))

        dump_xfb = bool(args.out_mp4)
        backend = "Vulkan" if dump_xfb else args.backend
        (user_dir / "Dump/Textures").mkdir(parents=True, exist_ok=True)
        (user_dir / "Config/GFX.ini").write_text(
            f"[Hardware]\nAdapter = {args.adapter}\n"
            f"[Settings]\nBackend = {backend}\nDumpTextures = False\nDumpFrames = False\n"
            f"DumpXFBTarget = {'True' if dump_xfb else 'False'}\nDumpEFBTarget = False\n"
            f"InternalResolution = 1\nShowFPS = False\n"
        )

        lock_fifo = run_root / "lockstep"
        ipc = DolphinIPC(user_dir, lockstep_fifo=lock_fifo, sock_timeout=args.timeout)
        env = dict(os.environ, DOLPHIN_LOCKSTEP=str(lock_fifo))
        log_fp = open(run_root / "dolphin.log", "w")
        proc = subprocess.Popen(
            [
                dolphin_bin, "-u", str(user_dir), "-p", "headless", "-v", backend,
                "-C", "Dolphin.Core.CPUThread=False", "-C", "Dolphin.Core.EmulationSpeed=0",
                "-C", "Dolphin.Core.SIDevice0=6", "-C", "Dolphin.Interface.ConfirmStop=False",
                "-e", wbfs,
            ],
            env=env, stdout=log_fp, stderr=subprocess.STDOUT,
        )
        sched = build_tt_menu_schedule(course, driver, vehicle, auto_drift)

    filt = FieldFilter()
    sched_idx = 0
    menu_btn = 0
    last_timer = -1
    prev_st0 = 0
    prev_st1 = 0
    pad = (0, 0, 0)
    final_vals = None

    try:
        while True:
            vals = filt(ipc.recv())
            timer, stage = vals[0], vals[1]
            if last_timer < 0:
                if stage != 1 or timer > 2:
                    if args.mode == "lockstep":
                        if ipc.field_count > sched[-1][0] + 2400:
                            raise RuntimeError("Dolphin never reached Time Trial countdown after menu")
                        while sched_idx < len(sched) and sched[sched_idx][0] <= ipc.field_count:
                            menu_btn = sched[sched_idx][1]
                            sched_idx += 1
                        ipc.send_pad(menu_btn, 0, 0)
                    continue
                if args.mode == "lockstep":
                    live_cfg = (
                        vals[FIELD_IDX["rc_mode"]],
                        vals[FIELD_IDX["rc_course"]],
                        vals[FIELD_IDX["rc_vehicle"]],
                        vals[FIELD_IDX["rc_character"]],
                    )
                    expect_cfg = (2, course["id"], vehicle, driver)
                    if live_cfg != expect_cfg:
                        raise RuntimeError(f"Unexpected RaceConfig {live_cfg} != {expect_cfg}")
                print(
                    f"[dolphin] Race countdown reached at VI field {ipc.field_count} "
                    f"(course={course['szs']}, obs_dim={policy.obs_dim}, mode={args.mode})",
                    flush=True,
                )

            if timer != last_timer:
                if last_timer >= 0 and timer != last_timer + 1 and args.mode == "lockstep":
                    raise RuntimeError(f"race_timer discontinuity {last_timer} -> {timer}")

                # Match KartState::m_stickX/Y gating (csrc/engine/move.c:241,350):
                # RaceInputState (809B8F70 C 0 48 30/34) keeps live stick during OOB fall,
                # hit actions, cannons, and zippers, whereas KartState zeroes m_stickX/Y
                # at the start of the tick using the previous tick's status bits.
                live_obs_words = [int(v) & 0xFFFFFFFF for v in vals[:N_OBS_RAW]]
                st0_live = live_obs_words[FIELD_IDX["ground_flags"]]
                st1_live = live_obs_words[FIELD_IDX["state1"]]
                if stage >= 2 and (((st0_live & prev_st0) & 0x10) or ((st1_live & prev_st1) & 0x419)):
                    live_obs_words[FIELD_IDX["stick_x"]] = 0
                    live_obs_words[FIELD_IDX["stick_y"]] = 0
                prev_st0 = st0_live
                prev_st1 = st1_live

                # Check live 48-field RAM parity against BlueShell shadow state
                sim_words = bridge.raw_sim
                raw_mismatches = []
                phys_mismatches = []
                for i in range(N_OBS_RAW):
                    lv = live_obs_words[i]
                    sv = int(sim_words[i])
                    if lv != sv:
                        raw_mismatches.append(OBS_FIELDS[i][0])
                        m = STATE_PHYSICS_MASK.get(i, 0xFFFFFFFF)
                        if (lv & m) != (sv & m):
                            phys_mismatches.append(OBS_FIELDS[i][0])
                total_frames += 1
                if not raw_mismatches:
                    raw_exact_frames += 1
                if not phys_mismatches:
                    exact_frames += 1
                elif first_div is None:
                    first_div = (timer, phys_mismatches[:4])

                cur_lap = int(vals[FIELD_IDX["lap_word"]] >> 16)
                if cur_lap >= 2 and cur_lap not in lap_frames:
                    lap_frames[cur_lap] = timer
                    l1 = fmt_time(vals[FIELD_IDX["lap1_w1"]], vals[FIELD_IDX["lap1_w2"]])
                    l2 = fmt_time(vals[FIELD_IDX["lap2_w1"]], vals[FIELD_IDX["lap2_w2"]])
                    l3 = fmt_time(vals[FIELD_IDX["lap3_w1"]], vals[FIELD_IDX["lap3_w2"]])
                    print(f"[dolphin] Entered lap {cur_lap} at timer={timer} (lap1={l1} lap2={l2} lap3={l3})", flush=True)
                    if args.exit_lap and cur_lap >= args.exit_lap:
                        final_vals = list(vals)
                        break

                if timer >= args.max_frames or stage >= 3:
                    final_vals = list(vals)
                    break

                if timer < args.start_frame:
                    pad = prefix_pads.get(timer, (0, 0, 0))
                else:
                    obs = bridge.obs_from_live(
                        live_obs_words, has_prev, prev_act, policy.heads[2], policy.heads[3]
                    )
                    act = policy.step(obs, rng, deterministic=args.det)
                    pad = action_to_pad(*act)
                    prev_act = act
                    has_prev = True

                recorded[timer] = pad
                bridge.step_sim(*pad)
                last_timer = timer

            ipc.send_pad(*pad)
    finally:
        ipc.close()
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if args.out_mp4 and args.mode == "lockstep" and tmp_ctx is not None:
            tex_dir = Path(tmp_ctx.name) / "user/Dump/Textures"
            pngs = sorted(p for p in tex_dir.glob("xfb*.png"))
            if pngs:
                lst = Path(tmp_ctx.name) / "frames.txt"
                lst.write_text("".join(f"file '{p}'\nduration {1/60:.9f}\n" for p in pngs))
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-loglevel", "warning", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-r", "60", "-c:v", "libx264", "-profile:v", "main",
                        "-level", "4.0", "-crf", "17", "-bf", "0", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", args.out_mp4,
                    ],
                    check=True,
                )
                print(f"[dolphin] encoded {len(pngs)} XFB frames -> {args.out_mp4}")
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    elapsed = time.monotonic() - t0
    if final_vals is not None:
        fin = fmt_time(final_vals[FIELD_IDX["fin_w1"]], final_vals[FIELD_IDX["fin_w2"]])
        l1 = fmt_time(final_vals[FIELD_IDX["lap1_w1"]], final_vals[FIELD_IDX["lap1_w2"]])
        l2 = fmt_time(final_vals[FIELD_IDX["lap2_w1"]], final_vals[FIELD_IDX["lap2_w2"]])
        l3 = fmt_time(final_vals[FIELD_IDX["lap3_w1"]], final_vals[FIELD_IDX["lap3_w2"]])
    else:
        fin = l1 = l2 = l3 = "unfinished"

    status = "PASS" if (exact_frames == total_frames and total_frames > 0) else "DRIFT"
    print(
        f"PUFFER_DOLPHIN {status} mode={args.mode} course={course['szs']} obs_dim={policy.obs_dim} "
        f"exact={exact_frames}/{total_frames} raw_exact={raw_exact_frames}/{total_frames} "
        f"lap1={l1} lap2={l2} lap3={l3} finish={fin} first_div={first_div} elapsed={elapsed:.2f}s"
    )
    if args.out_pad:
        meta = {
            "course": course["szs"],
            "driver": driver,
            "vehicle": vehicle,
            "drift": auto_drift,
            "weights": Path(args.weights).name,
            "obs_dim": policy.obs_dim,
            "dolphin_exact": f"{exact_frames}/{total_frames}",
        }
        write_pad_tape(args.out_pad, meta, recorded)
        print(f"[dolphin] wrote {args.out_pad} ({len(recorded)} frames)")
    if args.mode == "lockstep" and status != "PASS":
        raise SystemExit(2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help="PufferLib 5.0 PufferNet .bin checkpoint")
    ap.add_argument("--course", default="kinoko_course", help="Course szs, id, or alias (e.g. mg, lc, gv2)")
    ap.add_argument("--driver", default="funky_kong", help="Driver name or id (default: funky_kong / 22)")
    ap.add_argument("--vehicle", default="flame_runner", help="Vehicle name or id (default: flame_runner / 23)")
    ap.add_argument("--auto-drift", action="store_true")
    ap.add_argument("--obs-dim", type=int, choices=(248, 312), default=None, help="Override auto-inferred obs dim")
    ap.add_argument("--hidden", type=int, default=None, help="Override auto-inferred hidden size")
    ap.add_argument("--layers", type=int, default=None, help="Override auto-inferred MinGRU layers")
    ap.add_argument("--det", action="store_true", help="Deterministic argmax actions (recommended for 0-ULP)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mode", choices=("lockstep", "stock", "sim-check"), default="lockstep")
    ap.add_argument("--max-frames", type=int, default=12000, help="Max race_timer frames to run")
    ap.add_argument("--exit-lap", type=int, default=0, help="Stop once kart enters this lap (e.g. 2 for Lap 1 test)")
    ap.add_argument("--prefix-pad", default="", help="Optional .pad tape replayed before --start-frame")
    ap.add_argument("--start-frame", type=int, default=0, help="race_timer frame where policy takes control")
    ap.add_argument("--out-pad", default="", help="Save executed controller tape (.pad)")
    ap.add_argument("--out-mp4", default="", help="Dump 60 fps Vulkan XFB MP4 (lockstep mode)")
    ap.add_argument("--disc-dir", default=os.environ.get("MKW_DISC_DIR", ""), help="Extracted RMCE01 DATA/files")
    ap.add_argument("--blueshell-dir", default=os.environ.get("BLUESHELL_DIR", ""))
    ap.add_argument("--lib", default="", help="Path to libblueshell.so")
    ap.add_argument("--dolphin-bin", default="", help="Patched dolphin-emu-nogui (lockstep mode)")
    ap.add_argument("--wbfs", default="", help="Path to RMCE01.wbfs/.iso (lockstep mode)")
    ap.add_argument("--template-dir", default="", help="Dolphin template user dir (lockstep mode)")
    ap.add_argument("--save-unlock", default="", help="Unlocked Wii save dir with rksys.dat (lockstep mode)")
    ap.add_argument("--dolphin-user", default="~/.local/share/dolphin-emu", help="Stock Dolphin user dir (--mode stock)")
    ap.add_argument("--backend", default="Null", help="Dolphin video backend (Null or Vulkan)")
    ap.add_argument("--adapter", type=int, default=0, help="Vulkan GPU adapter index")
    ap.add_argument("--timeout", type=float, default=180.0, help="MemoryWatcher socket timeout (s)")
    args = ap.parse_args()

    if not args.disc_dir:
        raise SystemExit("Set MKW_DISC_DIR or pass --disc-dir pointing to extracted RMCE01 DATA/files")

    course = course_lookup(args.course)
    driver = char_lookup(args.driver)
    vehicle = vehicle_lookup(args.vehicle)
    auto_drift = int(args.auto_drift)

    policy = PufferNetPolicy(args.weights, obs_dim=args.obs_dim, hidden=args.hidden, layers=args.layers)
    print(
        f"[policy] loaded {args.weights}: obs_dim={policy.obs_dim} hidden={policy.hidden} "
        f"layers={policy.num_layers} heads={policy.heads} params={policy.n_floats}"
    )

    prefix_pads = {}
    if args.prefix_pad:
        _, prefix_pads = read_pad_tape(args.prefix_pad)
        print(f"[prefix] loaded {args.prefix_pad} ({len(prefix_pads)} frames, start_frame={args.start_frame})")

    lib_path = resolve_blueshell_lib(args.lib, args.blueshell_dir)
    bridge = BlueShellBridge(
        lib_path, args.disc_dir, course["id"], course["szs"], driver, vehicle, auto_drift, policy.obs_dim
    )
    try:
        if args.mode == "sim-check":
            run_sim_check(args, policy, bridge, course, driver, vehicle, auto_drift, prefix_pads)
        else:
            run_dolphin(args, policy, bridge, course, driver, vehicle, auto_drift, prefix_pads)
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
