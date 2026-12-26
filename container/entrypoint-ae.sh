#!/usr/bin/env bash
# Entrypoint for the AutoLALA ASPLOS '27 Artifact Evaluation container.
#
# Usage:
#   Interactive TUI wizard (default when attached to a TTY with no args):
#     podman run -it --rm -v "$PWD/ae-work:/work" autolala-ae:latest
#
#   CLI subcommands passed directly to `autolala-ae`:
#     podman run --rm -v "$PWD/ae-work:/work" autolala-ae:latest env
#     podman run --rm -v "$PWD/ae-work:/work" autolala-ae:latest status
#     podman run --rm -v "$PWD/ae-work:/work" autolala-ae:latest demo
#     podman run --rm -v "$PWD/ae-work:/work" autolala-ae:latest --mode quick run fa-accuracy
#     podman run --rm -v "$PWD/ae-work:/work" autolala-ae:latest compare fa-accuracy
#
#   Arbitrary tools or interactive shell:
#     podman run -it --rm -v "$PWD/ae-work:/work" autolala-ae:latest bash
#     podman run --rm autolala-ae:latest analyzer --help

set -euo pipefail

export AUTOLALA_AE_ROOT="${AUTOLALA_AE_ROOT:-/opt/autolala}"
export AUTOLALA_AE_WORK_DIR="${AUTOLALA_AE_WORK_DIR:-/work}"
export TERM="${TERM:-xterm-256color}"
export COLORTERM="${COLORTERM:-truecolor}"
export SYMBOLICA_HIDE_BANNER="${SYMBOLICA_HIDE_BANNER:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/.cache}"

mkdir -p "$AUTOLALA_AE_WORK_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" 2>/dev/null || true

if [[ $# -eq 0 ]]; then
  if [[ -t 0 && -t 1 ]]; then
    exec autolala-ae
  fi

  cat <<EOF
AutoLALA ASPLOS '27 Artifact Evaluation Container
  AUTOLALA_AE_ROOT     = ${AUTOLALA_AE_ROOT}
  AUTOLALA_AE_WORK_DIR = ${AUTOLALA_AE_WORK_DIR}

No interactive TTY detected. Attach a TTY to launch the Ratatui TUI wizard:
  podman run -it --rm -v "\$PWD/ae-work:/work" autolala-ae:latest

Or invoke a non-interactive CLI subcommand directly:
  env | status | demo | run <dataset> | compare <dataset> | reset [target]

EOF
  exec autolala-ae --help
fi

case "$1" in
  tui|run|status|env|compare|demo|reset|help|-*)
    exec autolala-ae "$@"
    ;;
  *)
    exec "$@"
    ;;
esac
