"""Export an editable stock-MuJoCo model with its referenced files."""

import argparse
import zipfile
from pathlib import Path

import mujoco

from dexmujoco.sim_model import resolve_scene_path


def export_mjcf(variant: str, output: Path) -> Path:
    """Write a new ZIP and return the entry point relative to its root."""
    model = resolve_scene_path(variant)
    family = model.parent
    files = {Path(path).resolve() for path in mujoco.mju_getXMLDependencies(str(model))}
    members = [(path, Path(family.name) / path.relative_to(family)) for path in sorted(files)]
    stream = output.open("xb")
    try:
        with stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(family / "LICENSE", "LICENSE")
            notice = family / "NOTICE"
            if notice.is_file():
                archive.write(notice, "NOTICE")
            for path, member in members:
                archive.write(path, member)
    except BaseException:
        output.unlink()
        raise
    return Path(family.name) / model.name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", help="Vega model variant")
    parser.add_argument("output", type=Path, help="new ZIP file to write")
    args = parser.parse_args()
    entry = export_mjcf(args.variant, args.output)
    print(f"Extract {args.output} and open {entry} in MuJoCo.")


if __name__ == "__main__":
    main()
