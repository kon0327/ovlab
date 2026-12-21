#!/usr/bin/env python3
"""Stage the OVLAB site and browser-only Studio in a new directory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
SITE = Path("docs/site")
EDITOR = Path("code/apps/workflow-builder")
# Explicit distribution lists keep private bundles, editor tests and personal files out.
SITE_FILES = ("index.html", "mark.svg", "ovlab.svg", "site.css", "site.js", "studio.png", "playground.png")
STUDIO_FILES = ("index.html", "styles.css", "catalog.js", "core.js", "dom.js", "studio.js", "blocks.js", "app.js")
REPOSITORY = "https://github.com/kon0327/ovlab"


def read(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"expected a regular file without symbolic links at {path}")
    return path.read_bytes()


def render(root, template, revision):
    version = read(root / "VERSION").decode().strip()
    if not re.fullmatch(r"[a-f0-9]{40}", revision) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("invalid revision or version")
    for guide in re.findall(r'href="@SOURCE@/([^"#]+)', template):
        if not (root / guide).is_file():
            raise ValueError(f"broken guide link to {guide}")
    return (template.replace("@SOURCE@", f"{REPOSITORY}/blob/{revision}")
            .replace("@VERSION@", version).replace("@REVISION@", revision))


def build(root, destination, revision):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError("choose a new output directory")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        for directory, target, files in ((SITE, stage, SITE_FILES), (EDITOR, stage / "studio", STUDIO_FILES)):
            target.mkdir(exist_ok=True)
            for name in files:
                data = read(root / directory / name)
                if name == "catalog.js":
                    catalog = json.loads(data.decode().split("window.OVLAB_BUILDER_CATALOG = ", 1)[-1].removesuffix(";\n"))
                    if catalog.get("private") is not False:
                        raise ValueError("only the public Studio catalog can be published")
                if name == "index.html":
                    html = data.decode()
                    if directory == SITE:
                        html = render(root, html, revision)
                    else:
                        # Keep hosted authoring offline, even under a local HTTP preview.
                        html = html.replace('<head>', """<head>
  <meta http-equiv="Content-Security-Policy" content="default-src 'self'; connect-src 'none'; style-src 'self' 'unsafe-inline'; object-src 'none'; base-uri 'none'; form-action 'none'">
  <link rel="icon" href="../mark.svg">""")
                        html = html.replace('href="index.html"', 'href="../"').replace(
                            'aria-label="OVLAB Workflow Studio"', 'aria-label="OVLAB homepage"')
                    data = html.encode()
                (target / name).write_bytes(data)
        (stage / ".nojekyll").touch()
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="a new directory for the static site")
    args = parser.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    build(ROOT, args.output, revision)
    print(f"Built {args.output} for OVLAB {revision[:10]}")
