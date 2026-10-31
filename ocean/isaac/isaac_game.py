#!/usr/bin/env python3
# Drives the real game (native Linux Afterbirth+ v1.06.T1) for traces and tests:
# launches it headless (Xvfb, muted, sandboxed save/mod dir, --luadebug) as our
# descendant so /proc/PID/mem is readable (ptrace_scope 1), installs the puffer mod,
# and talks to it in lockstep over TCP (mod/main.lua documents the protocol).
#
# Several instances can run at once: each takes its own port, X display and save/mod
# sandbox from ISAAC_PORT, ISAAC_DISPLAY and ISAAC_XDG (a new sandbox starts as a copy of
# the base one, its workshop mods disabled). A display that already has an X server (your
# desktop's :0, for isaac_watch.py) shows the game's window instead of a headless one;
# ISAAC_SOUND=1 lets it play sound (the traces are all recorded muted).
#
#   g = IsaacGame(["--set-stage=1", "--set-stage-type=0"])
#   kind, args = g.sync()          # e.g. ("F", [gameframe, isaacframe])
#   g.reply(["held 2"])            # commands for the mod, then "."
#   g.entities()                   # [(address, raw bytes)] of the room's update list
import os, shutil, signal, socket, struct, subprocess, time, zlib

GAME_DIR = os.environ.get("ISAAC_DIR",
    os.path.expanduser("~/.local/share/Steam/steamapps/common/The Binding of Isaac Rebirth"))
BASE_XDG = os.path.expanduser("~/.cache/isaac-decomp/xdg")
XDG = os.environ.get("ISAAC_XDG", BASE_XDG)
PORT = int(os.environ.get("ISAAC_PORT", "47100"))
DISPLAY = os.environ.get("ISAAC_DISPLAY", ":77")
SOUND = os.environ.get("ISAAC_SOUND") == "1"
SCOUT = os.path.expanduser("~/.local/share/Steam/ubuntu12_32/steam-runtime/run.sh")
MOD_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mod")
MODS = os.path.join(XDG, "binding of isaac afterbirth+ mods")

# Addresses in isaac.x64 (v1.06.T1, non-PIE)
G_GAME = 0xdbafb0
MT_STATE, MT_INDEX = 0xdbc740, 0xd691dc
G_MANAGER = 0xdbc4b0       # Manager*
SEEDS = 0xbc40              # Game+0xbc40: Seeds (start +4, stage seeds +0x18, player +0x4c)
SEEDS_INIT = (3, 23, 25)    # RNG::SetSeed's triplet for shift index 27 (Seeds::SetStartSeed)
MANAGER_FRAME = 0xf2d0     # 60 Hz frame counter (Isaac.GetFrameCount())
MANAGER_SOUNDS = 0xf020    # SoundEffects: vector of 0x110-byte SoundEffect, by sound id
GAME_ROOM = 0x99e8          # Game -> Room*
ROOM_ENTITYLIST = 0x15d0    # EntityList embedded in Room
EL_UPDATE, EL_UPDATE_N = 0x70, 0x7c
SIZES = {1: 0x3918, 2: 0x16d8, 3: 0x1638, 4: 0x778, 5: 0xc80, 6: 0xc40, 7: 0x880, 8: 0x870,
    9: 0x790, 1000: 0xcb0}
NPC_SIZE = 0x1a60


def white_png(w, h):
    # an opaque white RGBA sheet: the overlay's rectangles scale and tint it
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data)))
    rows = b"".join(b"\0" + b"\xff" * (4 * w) for _ in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def install():
    if not os.path.isdir(XDG):
        shutil.copytree(BASE_XDG, XDG, symlinks=True)
    dst = os.path.join(MODS, "puffer")
    os.makedirs(dst, exist_ok=True)
    for f in ("main.lua", "metadata.xml"):
        shutil.copy(os.path.join(MOD_SRC, f), os.path.join(dst, f))
    # the watcher's overlay sprite (a new file: it replaces none of the game's resources)
    gfx = os.path.join(dst, "resources", "gfx")
    os.makedirs(gfx, exist_ok=True)
    shutil.copy(os.path.join(MOD_SRC, "resources", "gfx", "puffer_px.anm2"), gfx)
    with open(os.path.join(gfx, "puffer_px.png"), "wb") as f:
        f.write(white_png(8, 8))
    for d in os.listdir(MODS):
        if d != "puffer" and os.path.isdir(os.path.join(MODS, d)):
            open(os.path.join(MODS, d, "disable.it"), "a").close()


def steam_running():
    # the Steam client (ubuntu12_32/steam). Without one the game's SteamAPI starts its own
    # through steam://run inside the game's environment (the hidden Xvfb display, the
    # sandboxed XDG dir), and the game quits; that hidden Steam then holds Steam's
    # single-instance lock, so the desktop's own Steam no longer opens
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open("/proc/%s/cmdline" % pid, "rb") as f:
                argv0 = f.read().split(b"\0", 1)[0]
        except OSError:
            continue
        if argv0.endswith(b"/ubuntu12_32/steam"):
            return True
    return False


class IsaacGame:
    def __init__(self, args=(), port=PORT, display=DISPLAY, log=None):
        if not steam_running():
            raise RuntimeError("Steam is not running: start it on the desktop first (without "
                "it the game starts its own, hidden on the virtual display)")
        install()
        if not os.path.exists("/tmp/.X11-unix/X%s" % display.lstrip(":").split(".")[0]):
            subprocess.Popen(["Xvfb", display, "-screen", "0", "1280x800x24", "-nolisten", "tcp"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(1)
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", port))
        self.srv.listen(4)
        self.srv.settimeout(120)
        env = dict(os.environ, DISPLAY=display, XDG_DATA_HOME=XDG, SteamAppId="250900",
            SteamGameId="250900", PUFFER_PORT=str(port), LD_LIBRARY_PATH="lib64")
        if not SOUND:
            env["ALSOFT_DRIVERS"] = "null"
        env.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())
        xauth = os.path.expanduser("~/.Xauthority")
        if "XAUTHORITY" not in env and os.path.exists(xauth):
            env["XAUTHORITY"] = xauth
        self.proc = subprocess.Popen(["steam-run", SCOUT, "./isaac.x64", "--luadebug"] + list(args),
            cwd=GAME_DIR, env=env, stdout=log or subprocess.DEVNULL, stderr=subprocess.STDOUT)
        self.conn = None
        self.accept()
        self.pid = self.find_pid()
        self.mem = open("/proc/%d/mem" % self.pid, "rb", buffering=0)
        self.wmem = os.open("/proc/%d/mem" % self.pid, os.O_RDWR)

    def accept(self):
        if self.conn:
            self.conn.close()
        self.conn, _ = self.srv.accept()
        self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.conn.settimeout(60)  # a game that stops syncing (game over) fails the run
        self.f = self.conn.makefile("rwb", buffering=0)

    def find_pid(self):
        stack = [self.proc.pid]
        while stack:
            p = stack.pop()
            try:
                if os.readlink("/proc/%d/exe" % p).endswith("isaac.x64"):
                    return p
            except OSError:
                pass
            for t in os.listdir("/proc/%d/task" % p):
                try:
                    stack += [int(c) for c in open("/proc/%d/task/%s/children" % (p, t)).read().split()]
                except OSError:
                    pass
        raise RuntimeError("isaac.x64 not found under pid %d" % self.proc.pid)

    def sync(self):
        # next message from the mod; a reconnect (Lua reload) is followed transparently
        lines = []
        while True:
            l = self.f.readline()
            if not l:
                self.accept()
                lines = []
                continue
            l = l.decode().rstrip("\n")
            if l == ".":
                break
            lines.append(l)
        p = lines[-1].split()
        return p[0], [int(x) for x in p[1:]]

    def reply(self, cmds=()):
        self.f.write(("".join(c + "\n" for c in cmds) + ".\n").encode())

    def lua(self, code):
        # runs code in the game while it waits at a sync point; returns its result string
        self.f.write(("lua %s\n" % code.replace("\n", " ")).encode())
        l = self.f.readline().decode().rstrip("\n")
        assert l.startswith("R "), l
        okf, res = l[2:].split(" ", 1)
        assert okf == "true", res
        return res

    def read(self, addr, n):
        self.mem.seek(addr)
        return self.mem.read(n)

    def u32(self, a):
        return struct.unpack("<I", self.read(a, 4))[0]

    def i32(self, a):
        return struct.unpack("<i", self.read(a, 4))[0]

    def f32(self, a):
        return struct.unpack("<f", self.read(a, 4))[0]

    def ptr(self, a):
        return struct.unpack("<Q", self.read(a, 8))[0]

    def game(self):
        return self.ptr(G_GAME)

    def room(self):
        return self.ptr(self.game() + GAME_ROOM)

    def mt(self):
        st = struct.unpack("<624Q", self.read(MT_STATE, 624 * 8))
        return [x & 0xffffffff for x in st], self.i32(MT_INDEX)

    def sounds(self):
        # the 60 Hz frame and, per sound id, (frame until which a replay is skipped, number
        # of samples): what decides whether SoundEffects::Play draws Random(samples)
        m = self.ptr(G_MANAGER)
        b, e = struct.unpack("<QQ", self.read(m + MANAGER_SOUNDS, 16))
        raw = self.read(b, e - b)
        return self.i32(m + MANAGER_FRAME), [struct.unpack_from("<i", raw, i + 4)[0]
            for i in range(0, len(raw), 0x110)], [struct.unpack_from("<i", raw, i + 0xf8)[0]
            for i in range(0, len(raw), 0x110)]

    def entities(self):
        el = self.room() + ROOM_ENTITYLIST
        arr, n = self.ptr(el + EL_UPDATE), self.u32(el + EL_UPDATE_N)
        out = []
        for a in struct.unpack("<%dQ" % n, self.read(arr, 8 * n)):
            t = self.i32(a + 0x30)
            out.append((a, self.read(a, SIZES.get(t, NPC_SIZE))))
        return out

    def write(self, addr, data):
        os.pwrite(self.wmem, data, addr)

    def set_start_seed(self, seed):
        # Seeds::SetStartSeed's inputs, without the seed-string round trip: the start
        # seed and the 13 stage seeds + player init seed its RNG(shift 27) derives
        s0, s1, s2 = SEEDS_INIT

        def nxt(x):
            x = (x ^ (x >> s0)) & 0xffffffff
            x = (x ^ ((x << s1) & 0xffffffff)) & 0xffffffff
            return (x ^ (x >> s2)) & 0xffffffff

        a = self.game()
        x = seed & 0xffffffff
        vals = []
        for _ in range(14):
            x = nxt(x)
            vals.append(x)
        self.write(a + SEEDS + 4, struct.pack("<I", seed & 0xffffffff))
        self.write(a + SEEDS + 0x18, struct.pack("<13I", *vals[:13]))
        self.write(a + SEEDS + 0x4c, struct.pack("<I", vals[13]))

    def close(self):
        # this instance only: other recorders may be running
        try:
            os.close(self.wmem)
        except OSError:
            pass
        try:
            os.kill(self.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        self.proc.terminate()
        self.proc.wait()
