"""Check exact travel graph matches against the 2004 game's scripted gates.

    python3 ocean/osrs/tools/over_open_edges.py <probe output> <skill_cache_dump dir> <lostcity-content/scripts>

A MATCH is a candidate traversal, not evidence that an account can earn its unlock. LostCity's [oplocN,name] / [opnpcN,name] handlers
(a specific name, not a _category) for that loc or npc (its gameval, a view's, or loc_<id> / npc_<id>) and op number run their own code
there, which a generic traversal skips. Each match prints the edge, the handler's file and the % vars its body reads; a quest var among
them, or a stat or held obj it tests (stat: / inv:), is a gate the engine may lack.
"""

import re
import sys
from pathlib import Path

HANDLER = re.compile(r"^\[(oploc|opnpc)([1-5]),([A-Za-z0-9_]+)\]")
ROW = re.compile(r"^MATCH\s+(req-met|req-unmet)\s+(\S+)\s+(loc|npc)\s+(\d+) '(.*)' x(\d+) -> (\S+) \(region [^)]*\)(?: req (.*))?$")


def defs(path, kind):
    out = {}
    for line in path.open(encoding="latin-1"):
        f = line.rstrip("\n").split("\t")
        ops = f[4:9] if kind == "npc" else f[5:10]
        views = [int(v) for v in f[10].split(";") if v not in ("", "-1")] if kind == "loc" and len(f) > 10 else []
        out[int(f[0])] = (f[1], ops, views)
    return out


def handlers(scripts):
    out = {}
    for path in scripts.rglob("*.rs2"):
        lines = path.read_text(encoding="latin-1").splitlines()
        for i, line in enumerate(lines):
            m = HANDLER.match(line)
            if not m or m.group(3).startswith("_"):
                continue
            body = []
            for nxt in lines[i + 1 :]:
                if nxt.startswith("["):
                    break
                body.append(nxt)
            text = "\n".join(body)
            reads = sorted(set(re.findall(r"%(\w+)", text)) | {f"stat:{m}" for m in re.findall(r"stat(?:_base)?\((\w+)\)", text)}
                           | {f"inv:{m}" for m in re.findall(r"inv_total\(\w+, (\w+)\)", text)})
            out[(m.group(1)[2:], m.group(3), int(m.group(2)))] = (path.relative_to(scripts), reads)
    return out


def main():
    probe, dump, scripts = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    table = {"loc": defs(dump / "locs.tsv", "loc"), "npc": defs(dump / "npcs.tsv", "npc")}
    hs = handlers(scripts)
    for line in probe.open(encoding="latin-1"):
        if not line.startswith("MATCH "):
            continue
        m = ROW.match(line.rstrip("\n"))
        if not m:
            raise ValueError(f"Malformed travel graph match: {line.rstrip()}")
        status, source, kind, ident, op, count, dest, req = m.groups()
        name, ops, views = table[kind][int(ident)]
        owners = [(name, ops)] + [(table["loc"][v][0], table["loc"][v][1]) for v in views if v in table["loc"]]
        for owner, owner_ops in owners:
            for k, o in enumerate(owner_ops):
                if o != op:
                    continue
                for key in ((kind, owner, k + 1), (kind, f"{kind}_{ident}", k + 1)):
                    if key in hs:
                        path, reads = hs[key]
                        print(f"OVER {source:<20} {kind} {ident:>5} {owner} '{op}' x{count} -> {dest} {status} '{req or ''}': {path} reads {' '.join(reads) or '-'}")


if __name__ == "__main__":
    main()
