#!/usr/bin/env python3
"""Build a public example catalog or a separate, explicitly private editor."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / 'code/apps', ROOT / 'code/packages'):
    for source in sorted(directory.glob('*/src')):
        sys.path.insert(0, str(source))

from ovlab_benchctl.workflow_catalog import (
    ASSETS, COMPONENTS, EDITOR, EXAMPLES, _input, build_catalog, catalog_bytes,
)


def main(argv=None, *, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--private", nargs="?", const=root / EDITOR / ".generated", type=Path, metavar="NEW_DIRECTORY",
                      help="export a standalone editor with local recipes to a new directory (default .generated/)")
    mode.add_argument("--check", action="store_true", help="compare the checked-in public snapshot without writing")
    args = parser.parse_args(argv)
    source = root / EDITOR
    target = source / "catalog.js"
    if args.private:
        destination = args.private.expanduser().absolute()
        if destination.exists() or destination.is_symlink() or destination.resolve() != destination:
            parser.error("--private requires a new directory outside symlinks")
        if destination.is_relative_to(root) and not destination.is_relative_to(source / ".generated"):
            parser.error("keep private bundles in the ignored .generated directory or outside the checkout")
    catalog = build_catalog(root, private=args.private is not None)
    data = catalog_bytes(catalog)
    if args.private:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
            stage = Path(tmp)
            for name in ASSETS:
                shutil.copyfile(_input(source, name), stage / name)
            (stage / "catalog.js").write_bytes(data)
            stage.rename(destination)
        print(f"Private editor: {destination / 'index.html'}")
    elif args.check:
        if target.read_bytes() != data:
            parser.error("public catalog is stale, run deploy/scripts/build-workflow-catalog.py")
    else:
        with tempfile.TemporaryDirectory(dir=source) as tmp:
            snapshot = Path(tmp) / "catalog.js"
            snapshot.write_bytes(data)
            snapshot.replace(target)
    print(f'{len(catalog["training"])} training profiles, {len(catalog["evaluation"])} evaluation profiles, '
          f'{len(catalog["workflows"])} workflows, {len(catalog["excluded"])} excluded')


if __name__ == "__main__":
    main()
