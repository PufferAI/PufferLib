"""Install or package only the generated files named by the world table manifest."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from osrs_asset_manifest import load_manifest, package_archive, sha256_file


OSRS = Path(__file__).resolve().parents[1]
MANIFEST = OSRS.parent / "osrs_world/tables_assets.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, metavar="DIST")
    args = parser.parse_args()
    spec = load_manifest(MANIFEST)
    files = [Path(name) for group in spec.required_groups for name in group.files]
    stamp = OSRS / "world/gen/.tables-sha256"
    if args.package or os.environ.get("OSRS_ASSET_SETUP_FORCE") != "1":
        # A copied set without its stamp may be from an earlier release.
        present = sum((OSRS / path).is_file() for path in files)
        stamped = stamp.exists()
        if (present not in (0, len(files))
                or (stamped and stamp.read_text().strip() != spec.archive.sha256)
                or (present and not stamped and not args.package)):
            raise SystemExit("Incomplete, unversioned or outdated world tables. Run ocean/osrs/tools/world_regen.sh or set OSRS_ASSET_SETUP_FORCE=1 to replace them.")
        if present and not args.package:
            return

    # Never extract an archive into the source tree or package the whole checkout.
    with tempfile.TemporaryDirectory(dir=OSRS) as tmp:
        stage = Path(tmp)
        if args.package:
            for path in files:
                (stage / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(OSRS / path, stage / path)
                (stage / path).chmod(0o644)
            archive = package_archive(spec, stage, args.package)
            print(f"{sha256_file(archive)}  {archive}")
            return

        env = os.environ.copy()
        env.setdefault("OSRS_ASSET_DOWNLOAD_DIR", str(OSRS / "data/.download"))
        env.update(OSRS_ASSET_MANIFEST=str(MANIFEST), OSRS_DATA_DIR=tmp)
        subprocess.run(["bash", OSRS / "scripts/setup-data.sh"], env=env, check=True)
        stamp.write_text("installing\n")
        for path in files:
            # Release members have mtime zero. Make must see restored headers as new.
            os.utime(stage / path)
            (stage / path).replace(OSRS / path)
        stamp.write_text(spec.archive.sha256 + "\n")


if __name__ == "__main__":
    main()
