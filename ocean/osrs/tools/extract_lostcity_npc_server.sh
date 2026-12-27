#!/bin/bash
set -euo pipefail
# extract_lostcity_npc_server.sh <lostcity-content/scripts> <out.tsv>
L=$1
out=$2
{
  printf '# LostCity Content 65b754f768b79b941b21b2a1eb3b0d1ecae3cdfe (2004, rev 274): huntmode, huntrange, attackrange, maxrange of every scripts/**/*.npc config that sets one, by debugname.\n'
  printf '# Absent = Engine-TS NpcType default (huntrange 0, attackrange 0, maxrange wanderrange+2). Joined to OSRS npcs by gameval (2004 debugnames survive as OSRS gamevals).\n'
  printf 'debugname\thuntmode\thuntrange\tattackrange\tmaxrange\n'
  find "$L" -name '*.npc' -print0 | sort -z | xargs -0 awk -F= '
    /^\[/ { if (n != "") print n "\t" hm "\t" hr "\t" ar "\t" mr; n = substr($0, 2, length($0) - 2); hm = hr = ar = mr = ""; next }
    $1 == "huntmode" { hm = $2 } $1 == "huntrange" { hr = $2 } $1 == "attackrange" { ar = $2 } $1 == "maxrange" { mr = $2 }
    END { if (n != "") print n "\t" hm "\t" hr "\t" ar "\t" mr }' | awk -F'\t' '$2 != "" || $3 != "" || $4 != "" || $5 != ""' | sort -u
} > "$out"
