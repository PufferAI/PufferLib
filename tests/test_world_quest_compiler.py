import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def quest_compiler(tmp_path_factory):
    # An area trigger lets us link the Jamila skill gate without loading NPCs or a disk cache.
    directory = tmp_path_factory.mktemp("quest_compiler")
    source = directory / "gate.c"
    executable = directory / "gate"
    source.write_text(r"""
#define main quest_generator_main
#include "ocean/osrs/tools/gen_osrs_quests.c"
#undef main

int main(int argc, char** argv) {
    NameId names[] = {{"first", 0}, {"fourth", 3}, {"second", 1}, {"third", 2}};
    QuestRow rows[] = {{.name = "first", .var = {VAR_VARP, 0}, .endstate = 1},
                       {.name = "second", .var = {VAR_VARP, 1}, .endstate = 1},
                       {.name = "third", .var = {VAR_VARP, 2}, .endstate = 1, .req_quest_count = 1, .req_quest_row = {0}},
                       {.name = "fourth", .var = {VAR_VARP, 3}, .endstate = 1, .req_quest_count = 1, .req_quest_row = {2}}};
    int indices[] = {0, 1, 2, 3};
    Cache cache = {.quests = rows, .quest_count = 4, .quest_of_row = indices, .row = {names, 4}};
    Compiler k = {.c = &cache, .cur_label = "end"};
    if (argc == 1) stage_outputs(".");
    add_node(&k, OSRS_QN_END, -1);
    for (int i = 1; i < argc; i++) compile_file(&k, argv[i]);
    Linked graph = link_content(&k);
    if (argc == 1) {
        // One quest and the rune category needed by the object-set emitter.
        NameId rune = {"airrune", 0};
        uint8_t bytes[] = {94, 0, 1, 0};
        CacheFile item = {.data = bytes, .size = sizeof(bytes)};
        cache.obj = (NameIndex){&rune, 1};
        cache.obj_files = (CacheGroup){1, indices, &item};
        cache.quest_count = 1;
        rows[0].display = "First";
        rows[0].parent_row = -1;
        cache.gv_varp = (GamevalTable){&rows[0].display, 1};
        emit(&k, &graph);
        publish_outputs();
        return 0;
    }
    if (k.content_quest_count) {
        check_completable(&k, &graph);
        return 0;
    }
    for (int n = graph.triggers[0].entry; n != OSRS_QUEST_NODE_END; n = graph.nodes[n].alt) {
        const OsrsQuestNode* node = &graph.nodes[n];
        if (node->kind != OSRS_QN_BRANCH || node->a != OSRS_QC_STAT_GE || node->b >= SKILL_COUNT || node->next != OSRS_QUEST_NODE_END)
            die("expected a skill gate that stops at the first unmet requirement");
        printf("%s %d\n", SKILL_NAMES[node->b], node->c);
    }
    return 0;
}
""")
    subprocess.run(
        ["cc", "-std=c11", "-D_DEFAULT_SOURCE", "-I.", source, "-o", executable, "-lz", "-lbz2", "-lm"],
        cwd=ROOT, check=True,
    )
    return executable


def test_failed_id_write_preserves_quest_outputs(quest_compiler, tmp_path):
    # The headers fit but the last file (the checked-in IDs) exceeds the file size limit.
    ids = b"n\t0\tend|0|0#0\n" + b"".join(f"t\t{i}\t{i}".encode() + b"x" * 2048 + b"\n" for i in range(16))
    original = {"osrs_quest_ids.tsv": ids, "osrs_quest_table_generated.h": b"previous table"}
    for name, data in original.items():
        (tmp_path / name).write_bytes(data)
    result = subprocess.run(
        ["bash", "-ec", 'trap "" XFSZ; ulimit -f 16; exec "$1"', "bash", quest_compiler],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 1, result.stderr
    assert "osrs_quest_ids.tsv" in result.stderr
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original

    subprocess.run([quest_compiler], cwd=tmp_path, check=True)
    assert (tmp_path / "osrs_quest_ids.tsv").read_bytes() == ids
    assert b"OSRS_QUEST_COUNT 1" in (tmp_path / "osrs_quest_table_generated.h").read_bytes()


def test_sibling_completion_cannot_be_farmed(quest_compiler, tmp_path):
    first, second = tmp_path / "first.qst", tmp_path / "second.qst"
    first.write_text("""quest first
var tally 2
area finish 3000 3000 3001 3001 0
on enter finish -> collect
collect:
  ifnot var tally >= 1 -> end
  complete
  end
""")
    second.write_text("""quest second
area start 3010 3010 3011 3011 0
on enter start -> reward
reward:
  if status second done -> end
  add tally 1
  complete
  end
""")
    result = subprocess.run([quest_compiler, first, second], capture_output=True, text=True)
    assert result.returncode == 1
    assert "1 quests never reach their endstate" in result.stderr
    assert [line.split()[1:3] for line in result.stdout.splitlines()] == [["first", "NO"], ["second", "yes"]]


@pytest.mark.parametrize("guard, possible", [("if", True), ("ifnot", False)])
def test_later_quest_cannot_already_be_done(quest_compiler, tmp_path, guard, possible):
    source = tmp_path / "first.qst"
    source.write_text(f"""quest first
area start 3000 3000 3001 3001 0
on enter start -> begin
begin:
  {guard} status fourth done -> end
  complete
  end
""")
    result = subprocess.run([quest_compiler, source], capture_output=True, text=True)
    assert result.returncode == (0 if possible else 1), result.stderr
    assert result.stdout.split()[1:3] == ["first", "yes" if possible else "NO"]


def compile_gate(compiler, tmp_path, guard):
    source = tmp_path / "gate.qst"
    source.write_text(
        "area bcs_upper_entry 3433 9241 3444 9256 2\n"
        "on enter bcs_upper_entry -> bcs_jamila\n"
        "bcs_jamila:\n"
        f"  {guard} -> end\n"
        "  end\n"
    )
    return subprocess.run([compiler, source], capture_output=True, text=True)


def test_quest_skill_gate(quest_compiler, tmp_path):
    guard = "ifnot stat agility >= 62 & stat firemaking >= 55 & stat crafting >= 55"
    result = compile_gate(quest_compiler, tmp_path, guard)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["agility 62", "firemaking 55", "crafting 55"]


@pytest.mark.parametrize("guard, error", [
    ("if", "if needs a condition before ->"),
    ("ifnot", "ifnot needs a condition before ->"),
    ("ifnot stat agility >= 62 &", "ifnot needs a condition before ->"),
    ("if stat agility >= 4294967358", "integer 4294967358 does not fit i32"),
    ("ifnot stat agility > 2147483647", "operand overflows i32"),
    ("if stat agility >= 62 -> end\0ignored", "NUL in quest source"),
])
def test_invalid_quest_gate(quest_compiler, tmp_path, guard, error):
    result = compile_gate(quest_compiler, tmp_path, guard)
    assert result.returncode == 1
    assert f"gate.qst:4: {error}" in result.stderr
