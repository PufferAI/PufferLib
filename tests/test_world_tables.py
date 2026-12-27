import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile


def test_world_tables_offline_round_trip(tmp_path):
    ocean = Path(__file__).resolve().parents[1] / "ocean"
    root = tmp_path / "ocean/osrs"
    shutil.copytree(ocean / "osrs/scripts", root / "scripts")
    manifest = tmp_path / "ocean/osrs_world/tables_assets.json"
    manifest.parent.mkdir()
    spec = json.loads((ocean / "osrs_world/tables_assets.json").read_text())
    files = [root / name for group in spec["required_groups"] for name in group["files"]]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(path.name)
    ledger = root / "world/gen/quests/osrs_quest_ids.tsv"
    ledger.write_text("local IDs")
    manifest.write_text(json.dumps(spec))
    dist = tmp_path / "dist"
    cmd = [sys.executable, root / "scripts/world_tables.py"]
    env = dict(os.environ, OSRS_ASSET_DOWNLOAD_DIR=str(dist), OSRS_ASSET_SETUP_FORCE="0")
    subprocess.run([*cmd, "--package", dist], env=env, check=True)
    archive = dist / spec["archive"]["name"]
    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == sorted(f'{spec["asset_version"]}/{p.relative_to(root)}' for p in files)
    spec["archive"]["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    spec["archive"]["url"] = archive.as_uri()
    manifest.write_text(json.dumps(spec))
    for path in files:
        path.unlink()
    index = dist / "archive.tsv"
    index.write_text("shared archive index")
    subprocess.run(cmd, env=env, check=True)
    assert index.read_text() == "shared archive index"
    assert set(dist.iterdir()) == {index, archive}
    assert all(p.read_text() == p.name for p in files)
    files[0].write_text("regenerated locally")
    subprocess.run(cmd, env=env, check=True)
    stamp = root / "world/gen/.tables-sha256"
    stamp.write_text("0" * 64 + "\n")
    assert subprocess.run(cmd, env=env).returncode != 0
    stamp.unlink()
    assert subprocess.run(cmd, env=env).returncode != 0
    stamp.write_text("regenerating\n")
    assert subprocess.run(cmd, env=env).returncode != 0
    stamp.unlink()
    files[-1].unlink()
    assert subprocess.run(cmd, env=env).returncode != 0
    assert files[0].read_text() == "regenerated locally"
    # A cached consumer of a local header must rebuild after restoring the release.
    cached = root / "cached"
    shutil.copyfile(files[0], cached)
    os.utime(cached, (1, 1))
    subprocess.run(cmd, env=dict(env, OSRS_ASSET_SETUP_FORCE="1"), check=True)
    assert all(p.read_text() == p.name for p in files)
    assert ledger.read_text() == "local IDs"
    subprocess.run(["make", "-f", "-"], cwd=root, input=f"cached: {files[0].name}\n\tcp $< $@\n", text=True, check=True)
    assert cached.read_text() == files[0].name


def test_world_setup_recovers_after_interrupted_extraction(tmp_path):
    ocean = Path(__file__).resolve().parents[1] / "ocean"
    spec = json.loads((ocean / "osrs_world/world_assets.json").read_text())
    source = tmp_path / "source.bin"
    source.write_bytes(b"world data\n" * 1024)
    archive = tmp_path / spec["archive"]["name"]
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source, arcname=f'{spec["asset_version"]}/world.bin')
    spec["archive"]["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    spec["archive"]["url"] = archive.as_uri()
    manifest = tmp_path / "world_assets.json"
    manifest.write_text(json.dumps(spec))
    data = tmp_path / "data"
    env = dict(os.environ, OSRS_ASSET_MANIFEST=str(manifest), OSRS_DATA_DIR=str(data),
               OSRS_ASSET_DOWNLOAD_DIR=str(tmp_path), OSRS_ASSET_SETUP_FORCE="0")
    setup = ocean / "osrs/scripts/setup-data.sh"
    result = subprocess.run(
        ["bash", "-ec", 'trap "" XFSZ; ulimit -f 1; exec bash "$1"', "bash", setup],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode != 0 and "world.bin" in result.stderr
    assert not (data / "world.bin").exists()
    subprocess.run(["bash", setup], env=env, check=True)
    assert (data / "world.bin").read_bytes() == source.read_bytes()
