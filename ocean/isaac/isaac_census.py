#!/usr/bin/env python3
# Sums ocean/isaac/isaac_census.c's EP lines (ocean/isaac/PORTING.md): how the episodes
# ended, by floor, the top fault lines (with the enclosing isaac.h function and the assert's
# comment) and the collectibles, trinkets and pocket items the faulting steps added, by name.
#
#   python3 ocean/isaac/isaac_census.py census-*.txt
import collections, os, re, sys
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.expanduser("~/.cache/isaac-decomp/abp/extracted/resources")
FLOOR = {1: "Basement 1", 2: "Basement 2", 3: "Caves 1", 4: "Caves 2", 5: "Depths 1",
    6: "Depths 2", 7: "Womb 1", 8: "Womb 2", 9: "Blue Womb", 10: "Sheol/Cathedral",
    11: "Dark Room/Chest", 12: "Void"}


def isaac_h_sites():
    # each isaac.h line's enclosing IS_FN and the assert's comment (its own or the line above)
    src = open(os.path.join(HERE, "isaac.h")).read().split("\n")
    fn, cur = [""], ""
    for line in src:
        m = re.match(r"IS_FN (?:IS_NOINLINE )?[\w\*\s]+?\b(is_\w+)\(", line)
        cur = m.group(1) if m else cur
        fn.append(cur)

    def site(line):
        text = src[line - 1].strip()
        comment = text.split("//", 1)[1].strip() if "//" in text else ""
        if not comment and line >= 2 and src[line - 2].strip().startswith("//"):
            comment = src[line - 2].strip()[2:].strip()
        return fn[line], text.split("//", 1)[0].strip()[:70], comment[:90]
    return site


def names():
    items, trinkets, cards = {}, {}, {}
    for e in ET.parse(os.path.join(RES, "items.xml")).getroot():
        if "id" in e.attrib:
            (trinkets if e.tag == "trinket" else items)[int(e.attrib["id"])] = e.attrib["name"]
    for e in ET.parse(os.path.join(RES, "pocketitems.xml")).getroot():
        if e.tag in ("card", "rune") and "id" in e.attrib:
            cards[int(e.attrib["id"])] = e.attrib["name"]
    return items, trinkets, cards


def main(paths):
    site = isaac_h_sites()
    items, trinkets, cards = names()
    ends, lines, floor_eps = (collections.Counter() for _ in range(3))
    by_floor = collections.defaultdict(collections.Counter)
    line_items = collections.defaultdict(collections.Counter)
    item_faults, trinket_faults, pocket_faults = (collections.Counter() for _ in range(3))
    for path in paths:
        for row in open(path):
            if not row.startswith("EP "):
                continue
            f = row.split()
            kv = dict(zip(f[2::2], f[3::2]))
            end, stage = f[1], int(kv["stage"])
            ends[end] += 1
            floor_eps[stage] += 1
            by_floor[stage][end] += 1
            if end != "fault":
                continue
            line = int(kv["line"])
            lines[line] += 1
            item, trinket, pocket = int(kv["item"]), int(kv["trinket"]), int(kv["pocket"])
            if item >= 0:
                item_faults[item] += 1
                line_items[line][item] += 1
            if trinket > 0:
                trinket_faults[trinket] += 1
            if pocket > 0:
                pocket_faults[(pocket, int(kv["card"]))] += 1
    n = sum(ends.values())
    print("episodes %d: %s" % (n, ", ".join("%s %d (%.0f%%)" % (k, v, 100.0 * v / n)
        for k, v in ends.most_common())))
    print("\nby floor (where the episode ended):")
    for s in sorted(floor_eps):
        print("  %-17s %5d episodes: %s" % (FLOOR.get(s, "stage %d" % s), floor_eps[s],
            ", ".join("%s %d" % kv for kv in by_floor[s].most_common())))
    print("\ntop fault lines:")
    for line, k in lines.most_common(40):
        fn, code, comment = site(line)
        top = ", ".join("%s x%d" % (items.get(i, i), m)
            for i, m in line_items[line].most_common(4))
        print("  %5d %5d  %-30s %-60s %s%s" % (k, line, fn, code, comment,
            "  [items: %s]" % top if top else ""))
    print("\ncollectibles the faulting step added:")
    for i, k in item_faults.most_common(40):
        print("  %4d  %3d %s" % (k, i, items.get(i, "?")))
    print("\ntrinkets the faulting step added:")
    for i, k in trinket_faults.most_common(20):
        print("  %4d  %3d %s" % (k, i, trinkets.get(i, "?")))
    print("\npocket items the faulting step added (a card or rune by id, a pill by colour):")
    for (i, card), k in pocket_faults.most_common(20):
        print("  %4d  %3d %s" % (k, i, cards.get(i, "?") if card else "pill colour"))


if __name__ == "__main__":
    main(sys.argv[1:])
