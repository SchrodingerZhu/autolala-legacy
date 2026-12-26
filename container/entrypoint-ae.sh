#!/usr/bin/env bash
# Entrypoint of the AutoLALA container.
#
#   podman run --rm -it -v "$PWD/ae-work:/work" autolala-ae          screens
#   podman run --rm -v "$PWD/ae-work:/work" autolala-ae run          run without screens
#   podman run --rm -it -v "$PWD/ae-work:/work" autolala-ae bash     shell
#
# `bash`, `sh` and a path such as `/bin/analyzer` start that program. All other words are
# arguments of `autolala-ae`, because `env` and `reset` are also programs in this image.

set -euo pipefail

case "${1:-}" in
  autolala-ae) shift ;;
  bash | sh | */*) exec "$@" ;;
esac

if [[ $# -eq 0 && ! (-t 0 && -t 1) ]]; then
  cat >&2 <<'EOF_HELP'
The screens need a terminal. Add "-it" after "podman run", or add "run" at the end of the command
to run everything without the screens.
EOF_HELP
  exit 2
fi

work=$AUTOLALA_AE_WORK_DIR
if ! probe=$(mktemp "$work/.write-test.XXXXXX" 2>/dev/null); then
  cat >&2 <<EOF_HELP
Cannot write to $work in the container. Mount a directory that you can write to:
    mkdir -p ae-work
    podman run --rm -it -v "\$PWD/ae-work:/work" autolala-ae
On a system with SELinux, use -v "\$PWD/ae-work:/work:Z".
EOF_HELP
  exit 1
fi
rm -f "$probe"

if ! mountpoint -q "$work"; then
  cat >&2 <<EOF_HELP
Warning: $work is not a mounted directory. The results are deleted together with the container.
To keep them, add -v "\$PWD/ae-work:/work" after "podman run".
EOF_HELP
  if [[ $# -eq 0 ]]; then
    read -rp "Press Enter to continue, or Ctrl+C to stop. "
  fi
fi

exec autolala-ae "$@"
