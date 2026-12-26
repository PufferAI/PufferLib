# /// script
# requires-python = ">=3.11"
# ///
"""Server-side skill joins from openrune-server (db69cb0c1e89), keyed by gameval.

Usage: extract_or_skill.py OPENRUNE_DIR depleted > skill_data/depleted.tsv
       extract_or_skill.py OPENRUNE_DIR burnt > skill_data/burnt_or.tsv
depleted: tree locs' loc.toml `next_loc_stage`, rock rows' Mining.kt `empty_rock_object`.
burnt: Cooking.kt cooking_foods rows, cooked output obj -> burnt obj.
"""

import re
import sys

root, mode = sys.argv[1], sys.argv[2]
tables = f"{root}/or-cache/src/main/kotlin/dev/openrune/tables/skills"
if mode == "depleted":
    print("# loc (gameval)\tdepleted loc (gameval)\tsource")
    cur = ""
    with open(f"{root}/.data/raw-cache/server/loc/loc.toml") as f:
        for line in f:
            m = re.match(r'id = "loc\.(\w+)"', line)
            if m:
                cur = m.group(1)
            m = re.search(r'next_loc_stage" = "loc\.(\w+)"', line)
            if m and re.search(r"tree|pine|achey", cur):
                print(f"{cur}\t{m.group(1)}\tOR db69cb0c1e89 loc.toml next_loc_stage")
    with open(f"{tables}/Mining.kt") as f:
        src = f.read()
    for row in re.split(r"row\(", src)[1:]:
        rocks = re.search(r"COL_ROCK_OBJECT,([^)]*)\)", row)
        empty = re.search(r'COL_EMPTY_ROCK,\s*"loc\.(\w+)"', row)
        if rocks and empty:
            for g in re.findall(r'"loc\.(\w+)"', rocks.group(1)):
                print(f"{g}\t{empty.group(1)}\tOR db69cb0c1e89 Mining.kt empty_rock_object")
elif mode == "burnt":
    print("# cooked obj (gameval)\tburnt obj (gameval)\tsource")
    with open(f"{tables}/Cooking.kt") as f:
        src = f.read()
    for row in re.split(r"row\(", src)[1:]:
        out = re.search(r'output\("obj\.(\w+)"\)', row)
        burnt = re.search(r'COL_BURNT,\s*"obj\.(\w+)"', row)
        if out and burnt:
            print(f"{out.group(1)}\t{burnt.group(1)}\tOR db69cb0c1e89 Cooking.kt cooking_foods burnt")
else:
    raise SystemExit(f"unknown mode {mode}")
