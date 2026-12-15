"""Local scheduler commands used only by the Slurm CLI tests."""


def scheduler_commands(tmp_path):
    commands = tmp_path / "commands"
    commands.mkdir()
    for name in ("sbatch", "scancel"):
        executable = commands / name
        executable.write_text("""#!/bin/bash
set -eu
echo "$(basename "$0") $*" >>"$FAKE_DIR/log"
if [ "$(basename "$0")" = sbatch ]; then
    job=$(( 1 + ${SLURM_JOB_ID:-400} ))
    cat > "$FAKE_DIR/$job"
    echo "$job;local"
fi
""")
        executable.chmod(0o700)
    return commands
