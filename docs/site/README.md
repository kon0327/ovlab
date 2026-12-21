# OVLAB project site

The [homepage](https://kon0327.github.io/ovlab/) and
[Workflow Studio](https://kon0327.github.io/ovlab/studio/) are static files.
The hosted editor uses the checked-in public catalog and stores drafts in the
browser. It cannot launch workloads. Local execution uses `./ovlab editor --serve`.

## Preview

From the repository root, use Python 3.10 or later. Each build takes a new
directory. The preview uses the same project subpath as GitHub Pages.

```bash
preview=$(mktemp -d)
python3 deploy/scripts/build-pages.py "$preview/ovlab"
python3 -m http.server --bind 127.0.0.1 --directory "$preview" 8080
```

Open [the local page](http://127.0.0.1:8080/ovlab/). Check both application
tabs, a narrow viewport and the editor's YAML export. Links to GitHub and the
quickstart use the current commit. Uncommitted guides become available on
GitHub after a commit, push and rebuild.

## Publish an update

GitHub Pages serves the root of `gh-pages`. The branch contains only the
generated site and the browser editor. Source and tests stay on the development
branch. Run the following from a clean checkout of the reviewed, pushed source
revision. Use the same pinned control cache as the Studio tests.

```bash
python deploy/scripts/build-workflow-catalog.py --check
publish=$(mktemp -d)
python3 deploy/scripts/build-pages.py "$publish/site"
git clone --single-branch --branch gh-pages https://github.com/kon0327/ovlab.git "$publish/current"
git -C "$publish/current" rm -r -- .
cp -R "$publish/site/." "$publish/current/"
git -C "$publish/current" add --all
git -C "$publish/current" diff --cached --stat
```

Review the staged paths. Only the files explicitly listed by the build script
and `.nojekyll` belong in the site. Publish from that temporary clone.

```bash
git -C "$publish/current" commit -m "Publish OVLAB site for $(git rev-parse --short HEAD)"
git -C "$publish/current" push origin gh-pages
```

Keep the public example catalog separate from private exports. Never publish
`.generated/`, local targets, personal experiments, tokens or run artifacts.
