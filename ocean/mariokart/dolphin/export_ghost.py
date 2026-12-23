#!/usr/bin/env python3
"""Export any PufferLib mariokart .pad tape to stock-Dolphin formats (zero mods).

Outputs:
  1. Official Mario Kart Wii .rkg Time Trial Ghost (--rkg out.rkg)
     - Valid RKGD 0x88 header, course/driver/vehicle/drift metadata, exact lap
       splits (auto-simulated via libblueshell.so when MKW_DISC_DIR is set),
       valid MKWii Mii block + CRC16, RLE face/direction/trick streams, and
       IEEE CRC32 footer.
  2. Direct Wii rksys.dat Personal-Best Ghost injection (--inject-rksys rksys.dat)
     - Writes the uncompressed .rkg into the course's exact PB slot, sets the
       three RKPD ghost bitfield bits (+0x04/+0x0C/+0x10), and updates both
       slot CRC32 and rksys.dat CRC32. Open completely unpatched stock Dolphin
       GUI -> Time Trials -> Course -> Watch Replay or Race Ghost!
  3. Official Dolphin 2512 .dtm Input Recording (--dtm out.dtm)
     - Exact 256-byte DTMHeader + 8-byte ControllerState structs matching
       Dolphin Source/Core/Core/Movie.h (RMCE01, Wii, GameCube Port 1).
     - Pass --with-menu to prepend the Time Trial menu navigation sequence.

Examples:
  # Export .rkg ghost + inject into stock Dolphin rksys.dat + export .dtm:
  python ocean/mariokart/dolphin/export_ghost.py /tmp/puffer_eval.pad \\
      --course mg --rkg /tmp/puffer_mg.rkg \\
      --inject-rksys ~/Dolphin/Wii/title/00010004/524d4345/data/rksys.dat \\
      --dtm /tmp/puffer_mg.dtm --with-menu
"""
import argparse
import ctypes as C
import os
import struct
import zlib
from pathlib import Path

import numpy as np

from puffer_dolphin import (
    BTN_A, BTN_B, BTN_DOWN, BTN_L, BTN_LEFT, BTN_R, BTN_RIGHT, BTN_UP,
    FIELD_IDX, MKW_STICK_S8, N_OBS_RAW, BlueShellBridge, build_tt_menu_schedule,
    char_lookup, course_lookup, read_pad_tape, resolve_blueshell_lib, vehicle_lookup,
)

# Exact rksys.dat ghost table constants (verified against live Dolphin saves)
GHOST_BASE = 0x28000
GHOST_SLOT = 0x2800
LICENSE_GHOSTS = 0xA5000

# Bytes 0x20..0x87: location + valid MKWii 'no name' Mii + Mii CRC16
DEFAULT_GHOST_MII = bytes.fromhex(
    "0000000000000000000000000000000000000000ffffffff000000000008006e006f0020006e0061006d0065"
    "000000000000404080000000ecff82d210048800318008a2088c0858144ab88d008a008a2504000000000000"
    "00000000000000000000000000009f51"
)

PB_SLOT = {
    "beginner_course": 0, "farm_course": 1, "kinoko_course": 2, "factory_course": 3,
    "castle_course": 4, "shopping_course": 5, "boardcross_course": 6, "truck_course": 7,
    "senior_course": 8, "water_course": 9, "volcano_course": 10, "treehouse_course": 11,
    "ridgehighway_course": 12, "desert_course": 13, "koopa_course": 14, "rainbow_course": 15,
    "old_heyho_gba": 16, "old_obake_sfc": 17, "old_mario_sfc": 18, "old_koopa_gba": 19,
    "old_sherbet_64": 20, "old_mario_64": 21, "old_donkey_64": 22, "old_koopa_64": 23,
    "old_peach_gc": 24, "old_mario_gc": 25, "old_waluigi_gc": 26, "old_donkey_gc": 27,
    "old_falls_ds": 28, "old_desert_ds": 29, "old_garden_ds": 30, "old_town_ds": 31,
}


# ---------------------------------------------------------------------------
# GC PAD -> RKG (face, dir, trick) encoding
# ---------------------------------------------------------------------------
def _stick_s8_to_rkg_levels(sx, sy):
    """Map GC PADStatus s8 (sx, sy) to MKWii RKG 0..14 grid indices."""
    best_d = 1 << 30
    bx, by = 7, 7
    for ix in range(15):
        row = MKW_STICK_S8[ix]
        for iy in range(15):
            tx, ty = row[iy]
            d = (sx - tx) * (sx - tx) + (sy - ty) * (sy - ty)
            if d < best_d:
                best_d = d
                bx, by = ix, iy
                if d == 0:
                    return bx, by
    return bx, by


def pad_to_rkg_tuple(btn, sx, sy):
    face = 0
    if btn & BTN_A:
        face |= 0x01
    if btn & BTN_R:
        face |= 0x0A
    elif btn & BTN_B:
        face |= 0x02
    if btn & BTN_L:
        face |= 0x04
    bx, by = _stick_s8_to_rkg_levels(sx, sy)
    direction = ((bx & 0x0F) << 4) | (by & 0x0F)
    trick = 0
    if btn & BTN_UP:
        trick = 1
    elif btn & BTN_DOWN:
        trick = 2
    elif btn & BTN_LEFT:
        trick = 3
    elif btn & BTN_RIGHT:
        trick = 4
    return face, direction, trick


def _rle_u8(values):
    out = bytearray()
    if not values:
        return out, 0
    cur, run = values[0], 1
    count = 0
    for v in values[1:]:
        if v == cur and run < 255:
            run += 1
        else:
            out.append(cur & 0xFF)
            out.append(run & 0xFF)
            count += 1
            cur, run = v, 1
    out.append(cur & 0xFF)
    out.append(run & 0xFF)
    count += 1
    return out, count


def _rle_trick(values):
    out = bytearray()
    if not values:
        return out, 0
    cur, run = values[0], 1
    count = 0
    for v in values[1:]:
        if v == cur and run < 4095:
            run += 1
        else:
            out.append(((cur & 0x07) << 4) | ((run >> 8) & 0x0F))
            out.append(run & 0xFF)
            count += 1
            cur, run = v, 1
    out.append(((cur & 0x07) << 4) | ((run >> 8) & 0x0F))
    out.append(run & 0xFF)
    count += 1
    return out, count


def _pack_rkg_time(total_ms):
    total_ms = max(0, int(round(total_ms)))
    mins = min(99, total_ms // 60000)
    secs = (total_ms // 1000) % 60
    ms = total_ms % 1000
    v = ((mins & 0x7F) << 17) | ((secs & 0x7F) << 10) | (ms & 0x3FF)
    return bytes([(v >> 16) & 0xFF, (v >> 8) & 0xFF, v & 0xFF])


def compute_lap_splits_ms(pads, course, driver, vehicle, auto_drift, disc_dir, lib_path):
    """Simulate the .pad tape through libblueshell.so to get exact lap split times."""
    n = max(pads) + 1 if pads else 0
    if not disc_dir or not lib_path or n == 0:
        race_frames = max(0, n - 240)
        tot_ms = race_frames * 1000.0 / 60.0
        return tot_ms, [tot_ms / 3.0] * 3

    bridge = BlueShellBridge(lib_path, disc_dir, course["id"], course["szs"], driver, vehicle, auto_drift, 248)
    lap_cross = {}
    try:
        for f in range(n):
            btn, sx, sy = pads.get(f, (0, 0, 0))
            raw = bridge.step_sim(btn, sx, sy)
            cur_lap = int(raw[FIELD_IDX["lap_word"]] >> 16)
            if cur_lap >= 2 and cur_lap not in lap_cross:
                lap_cross[cur_lap] = f + 1
            if int(raw[FIELD_IDX["stage"]]) >= 3 and 4 not in lap_cross:
                lap_cross[4] = f + 1
                break
    finally:
        bridge.close()

    def f2ms(df):
        return max(0.0, df) * 1001.0 / 60.0

    f0 = 240
    l1_f = lap_cross.get(2, max(f0, n))
    l2_f = lap_cross.get(3, l1_f)
    l3_f = lap_cross.get(4, max(l2_f, n))
    s1 = f2ms(l1_f - f0)
    s2 = f2ms(max(0, l2_f - l1_f))
    s3 = f2ms(max(0, l3_f - l2_f))
    total = s1 + s2 + s3 if 4 in lap_cross else f2ms(max(0, n - f0))
    return total, [s1, s2, s3]


def build_rkg_bytes(pads, course_id, driver_id, vehicle_id, auto_drift, total_ms, lap_splits_ms,
                    ghost_type=1, controller_id=3):
    """Build an official uncompressed MKWii .rkg file (valid CRC32 footer)."""
    n_frames = (max(pads) + 1) if pads else 0
    faces, dirs, tricks = [], [], []
    for f in range(n_frames):
        btn, sx, sy = pads.get(f, (0, 0, 0))
        fa, di, tr = pad_to_rkg_tuple(btn, sx, sy)
        faces.append(fa)
        dirs.append(di)
        tricks.append(tr)

    f_bytes, f_cnt = _rle_u8(faces)
    d_bytes, d_cnt = _rle_u8(dirs)
    t_bytes, t_cnt = _rle_trick(tricks)
    inp_body = struct.pack(">HHHH", f_cnt, d_cnt, t_cnt, 0) + f_bytes + d_bytes + t_bytes
    if len(inp_body) > GHOST_SLOT - 0x8C:
        raise ValueError(
            f"Uncompressed RKG input body ({len(inp_body)} B) exceeds single-slot max ({GHOST_SLOT - 0x8C} B)"
        )

    hdr = bytearray(0x88)
    hdr[0:4] = b"RKGD"
    # 0x04..0x06: finishing time (24 bits), 0x07: course_id (6 bits << 2)
    hdr[4:7] = _pack_rkg_time(total_ms)
    hdr[7] = (course_id & 0x3F) << 2
    # 0x08..0x0B: vehicle (6b), driver (6b), year (7b, 2026->26), month (4b), day (5b), controller (4b)
    w1 = (
        ((vehicle_id & 0x3F) << 26)
        | ((driver_id & 0x3F) << 20)
        | ((26 & 0x7F) << 13)
        | ((12 & 0x0F) << 9)
        | ((20 & 0x1F) << 4)
        | (controller_id & 0x0F)
    )
    struct.pack_into(">I", hdr, 0x08, w1)
    # 0x0C..0x0D: compressed(0) at bit 11, ghost_type (7b) at bits 2..8, auto_drift (1b) at bit 1
    w2_hi = ((ghost_type & 0x7F) << 2) | ((auto_drift & 1) << 1)
    struct.pack_into(">HH", hdr, 0x0C, w2_hi, len(inp_body))
    # 0x10: lap count, 0x11..0x19: 3 lap times (3 bytes each)
    hdr[0x10] = 3
    for i, lms in enumerate(lap_splits_ms[:3]):
        hdr[0x11 + 3 * i : 0x14 + 3 * i] = _pack_rkg_time(lms)
    # 0x20..0x87: valid MKWii Mii + CRC16
    hdr[0x20:0x88] = DEFAULT_GHOST_MII

    payload = bytes(hdr) + bytes(inp_body)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return payload + struct.pack(">I", crc)


def inject_rkg_into_rksys(rksys_path, rkg_bytes, course_szs, license_idx=0):
    """Inject uncompressed RKG into a Wii rksys.dat PB ghost slot and fix CRCs."""
    p = Path(rksys_path)
    d = bytearray(p.read_bytes())
    if len(d) < GHOST_BASE + (license_idx + 1) * LICENSE_GHOSTS:
        raise ValueError(f"{rksys_path}: file too small ({len(d)} B) to be a valid MKWii rksys.dat")
    blob = rkg_bytes[:-4]  # strip standalone file CRC32; slot has its own CRC32 at +0x27FC
    slot = PB_SLOT[course_szs]
    off = GHOST_BASE + license_idx * LICENSE_GHOSTS + slot * GHOST_SLOT
    slot_buf = bytearray(GHOST_SLOT)
    slot_buf[: len(blob)] = blob
    struct.pack_into(">I", slot_buf, GHOST_SLOT - 4, zlib.crc32(bytes(slot_buf[: GHOST_SLOT - 4])) & 0xFFFFFFFF)
    d[off : off + GHOST_SLOT] = slot_buf

    lic = 0x08 + license_idx * 0x8CC0
    for fo in (0x04, 0x0C, 0x10):
        v = struct.unpack_from(">I", d, lic + fo)[0] | (1 << slot)
        struct.pack_into(">I", d, lic + fo, v)
    struct.pack_into(">I", d, 0x27FFC, zlib.crc32(bytes(d[:0x27FFC])) & 0xFFFFFFFF)
    p.write_bytes(bytes(d))
    return {"slot": slot, "offset": off, "course": course_szs}


# ---------------------------------------------------------------------------
# Dolphin 2512 .dtm Input Recording exporter (matches Source/Core/Core/Movie.h)
# ---------------------------------------------------------------------------
def _pack_dtm_controller_state(btn, sx, sy):
    """Pack one 8-byte Dolphin Movie::ControllerState (little-endian bitfields)."""
    bits = 0
    if btn & 0x1000: bits |= (1 << 0)   # Start
    if btn & BTN_A:  bits |= (1 << 1)   # A
    if btn & BTN_B:  bits |= (1 << 2)   # B
    if btn & 0x0400: bits |= (1 << 3)   # X
    if btn & 0x0800: bits |= (1 << 4)   # Y
    if btn & 0x0010: bits |= (1 << 5)   # Z
    if btn & BTN_UP:    bits |= (1 << 6)
    if btn & BTN_DOWN:  bits |= (1 << 7)
    if btn & BTN_LEFT:  bits |= (1 << 8)
    if btn & BTN_RIGHT: bits |= (1 << 9)
    if btn & BTN_L:     bits |= (1 << 10)
    if btn & BTN_R:     bits |= (1 << 11)
    bits |= (1 << 14)                   # is_connected = 1

    trig_l = 255 if (btn & BTN_L) else 0
    trig_r = 255 if (btn & BTN_R) else 0
    ax = max(0, min(255, 128 + int(sx)))
    ay = max(0, min(255, 128 + int(sy)))
    return struct.pack("<HBBBBBB", bits, trig_l, trig_r, ax, ay, 128, 128)


def build_dtm_bytes(pads, course, driver, vehicle, auto_drift, with_menu=False, author="PufferLib 5.0"):
    """Build a valid 256-byte header + 8*N byte Dolphin 2512 .dtm movie file."""
    states = bytearray()
    if with_menu:
        sched = build_tt_menu_schedule(course, driver, vehicle, auto_drift)
        menu_end = sched[-1][0] + 180
        idx, cur_btn = 0, 0
        for f in range(menu_end):
            while idx < len(sched) and sched[idx][0] <= f:
                cur_btn = sched[idx][1]
                idx += 1
            states.extend(_pack_dtm_controller_state(cur_btn, 0, 0))

    n_race = (max(pads) + 1) if pads else 0
    for f in range(n_race):
        btn, sx, sy = pads.get(f, (0, 0, 0))
        states.extend(_pack_dtm_controller_state(btn, sx, sy))

    total_frames = len(states) // 8
    hdr = bytearray(256)
    hdr[0:4] = b"DTM\x1a"
    hdr[4:10] = b"RMCE01"
    hdr[10] = 1                  # bWii = true
    hdr[11] = 0x01               # controllers = GC Port 1
    hdr[12] = 0                  # bFromSaveState = false
    struct.pack_into("<QQQ", hdr, 13, total_frames, total_frames, 0)  # frameCount, inputCount, lagCount
    struct.pack_into("<QI", hdr, 37, 0, 0)                            # uniqueID, numRerecords
    author_b = author.encode("utf-8")[:32]
    hdr[49 : 49 + len(author_b)] = author_b
    hdr[81:85] = b"Null"         # videoBackend
    hdr[97:100] = b"HLE"         # audioEmulator
    # bSaveConfig=0 (use user's stock Dolphin config cleanly)
    hdr[137] = 0
    # tickCount (approximate 486MHz / 60Hz ticks per frame)
    struct.pack_into("<Q", hdr, 237, total_frames * 8100000)
    return bytes(hdr) + bytes(states)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pad_file", help="Input .pad controller tape (e.g. from MKW_EXPORT_PAD)")
    ap.add_argument("--course", default="", help="Course szs, id, or alias (overrides .pad header)")
    ap.add_argument("--driver", default="", help="Driver name or id (overrides .pad header, default 22)")
    ap.add_argument("--vehicle", default="", help="Vehicle name or id (overrides .pad header, default 23)")
    ap.add_argument("--auto-drift", action="store_true")
    ap.add_argument("--rkg", default="", help="Output official Mario Kart Wii .rkg ghost path")
    ap.add_argument("--inject-rksys", default="", help="Inject PB ghost into this Wii rksys.dat file")
    ap.add_argument("--license", type=int, default=0, help="rksys.dat license index 0..3 (default: 0)")
    ap.add_argument("--dtm", default="", help="Output stock Dolphin 2512 .dtm movie path")
    ap.add_argument("--with-menu", action="store_true", help="Prepend Time Trial menu sequence to .dtm")
    ap.add_argument("--disc-dir", default=os.environ.get("MKW_DISC_DIR", ""), help="For exact lap split timing")
    ap.add_argument("--blueshell-dir", default=os.environ.get("BLUESHELL_DIR", ""))
    ap.add_argument("--lib", default="", help="Optional path to libblueshell.so")
    args = ap.parse_args()

    if not (args.rkg or args.inject_rksys or args.dtm):
        raise SystemExit("Specify at least one output: --rkg, --inject-rksys, or --dtm")

    meta, pads = read_pad_tape(args.pad_file)
    course = course_lookup(args.course or meta.get("course", "kinoko_course"))
    driver = char_lookup(args.driver or meta.get("driver", "22"))
    vehicle = vehicle_lookup(args.vehicle or meta.get("vehicle", "23"))
    auto_drift = int(args.auto_drift or str(meta.get("drift", "0")).lower() in ("1", "true", "auto"))

    lib_path = None
    if args.disc_dir:
        try:
            lib_path = resolve_blueshell_lib(args.lib, args.blueshell_dir)
        except FileNotFoundError:
            lib_path = None

    if args.rkg or args.inject_rksys:
        total_ms, splits_ms = compute_lap_splits_ms(
            pads, course, driver, vehicle, auto_drift, args.disc_dir, lib_path
        )
        rkg_bytes = build_rkg_bytes(
            pads, course["id"], driver, vehicle, auto_drift, total_ms, splits_ms
        )
        if args.rkg:
            Path(args.rkg).parent.mkdir(parents=True, exist_ok=True)
            Path(args.rkg).write_bytes(rkg_bytes)
            print(
                f"[rkg] wrote {args.rkg} ({len(rkg_bytes)} B, course={course['szs']}, "
                f"frames={max(pads)+1 if pads else 0}, splits_ms={[round(x,1) for x in splits_ms]})"
            )
        if args.inject_rksys:
            info = inject_rkg_into_rksys(args.inject_rksys, rkg_bytes, course["szs"], args.license)
            print(
                f"[rksys] injected PB ghost into {args.inject_rksys} "
                f"(license={args.license}, slot={info['slot']}, offset=0x{info['offset']:X}, course={course['szs']})"
            )

    if args.dtm:
        dtm_bytes = build_dtm_bytes(pads, course, driver, vehicle, auto_drift, with_menu=args.with_menu)
        Path(args.dtm).parent.mkdir(parents=True, exist_ok=True)
        Path(args.dtm).write_bytes(dtm_bytes)
        n_polls = (len(dtm_bytes) - 256) // 8
        print(
            f"[dtm] wrote {args.dtm} ({len(dtm_bytes)} B, {n_polls} polls, "
            f"with_menu={args.with_menu}, course={course['szs']})"
        )


if __name__ == "__main__":
    main()
