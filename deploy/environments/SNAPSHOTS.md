# Environment evidence

The replay and portable recipes now live in their environment directories.
The [manifest](snapshots.sha256) records all 48 original files including the
2026-07 and 2026-10 captures. They are retained at OVLAB commit
`c131450cfe67662f236f416f98d1171b5e9ae322`. A full checkout with this
commit can restore them offline. From the project root, run

```bash
set -eo pipefail
destination="$(mktemp -d)"
git archive c131450cfe67662f236f416f98d1171b5e9ae322 -- deploy/environments |
  tar -xf - -C "$destination"
(cd "$destination" && sha256sum --check -) <deploy/environments/snapshots.sha256
```

The optional local copy at `deploy/environments/.archive/environments-c131450.tar.gz`
contains just those 48 files. Its SHA-256 is
`7c2eb05bdb5e6265fecf974140b74c48df58aacda74c8f2716c5d3f8dc8ff2c2`.
The Git revision is the portable source of truth. Use the same manifest to
check a local extraction. Keep any future machine-specific captures under
`<environment>/snapshots/<date>/` and review their contents before publication.
