#!/usr/bin/env bash
# Verify a BUILT WHEEL against `qe_run` from the same engine commit.
#
#   tools/verify-wheel.sh [path/to/quant_engine_py-*.whl]
#
# The release gate for this package. `build-wheel.sh` proves the wheel
# imports; this proves it computes what the engine computes:
#
#   1. installs the wheel into a brand-new venv and nothing else, so
#      the only code present is what the wheel carries and declares;
#   2. imports it with `python -I` from outside this tree, and checks
#      that `qe` came from that venv and reports the submodule's version
#      AND commit;
#   3. runs the whole test suite against THAT install, the qe_run parity
#      test included, with a missing qe_run made a failure, not a skip.
#
# A run against the source tree or an editable install proves nothing
# about the file that would be uploaded.
#
# Env: PY (interpreter to make the venv from), QE_RUN (default: the
# one tools/build-qe-run.sh builds), VENV_DIR (keep the venv here
# instead of a temp dir that is deleted on exit).
set -euo pipefail

fail() { echo "error: $*" >&2; exit 1; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUB="$HERE/extern/quant-engine"

WHEEL="${1:-}"
if [[ -z "$WHEEL" ]]; then
    shopt -s nullglob
    wheels=("$HERE/dist"/*.whl)
    [[ ${#wheels[@]} -eq 1 ]] || fail "expected one wheel in dist/, found ${#wheels[@]}; pass its path"
    WHEEL="${wheels[0]}"
fi
[[ -f "$WHEEL" ]] || fail "$WHEEL does not exist"
WHEEL="$(cd "$(dirname "$WHEEL")" && pwd)/$(basename "$WHEEL")"

QE_RUN="${QE_RUN:-$HERE/build/qe_run/bin/qe_run}"
[[ -x "$QE_RUN" ]] || fail "$QE_RUN not built — run tools/build-qe-run.sh"

PY="${PY:-}"
if [[ -z "$PY" ]]; then
    if [[ -x "$HERE/.venv/bin/python" ]]; then PY="$HERE/.venv/bin/python"; else PY="$(command -v python3)"; fi
fi

EXPECT_COMMIT="$(git -C "$SUB" rev-parse HEAD)"
EXPECT_VERSION="$("$QE_RUN" --version | awk '{print $2}')"
EXPECT_VERSION="${EXPECT_VERSION#v}"

if [[ -n "${VENV_DIR:-}" ]]; then
    [[ ! -e "$VENV_DIR" ]] || fail "$VENV_DIR exists; a reused venv is not a clean one"
    VENV="$VENV_DIR"
else
    VENV="$(mktemp -d)/venv"
    trap 'rm -rf "$(dirname "$VENV")"' EXIT
fi

echo "==> wheel      $(basename "$WHEEL")"
echo "    size       $(wc -c < "$WHEEL" | tr -d ' ') bytes"
echo "    sha256     $(shasum -a 256 "$WHEEL" | awk '{print $1}')"
echo "==> qe_run     $QE_RUN ($("$QE_RUN" --version))"
echo "==> submodule  $EXPECT_COMMIT"

"$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --quiet --disable-pip-version-check "$WHEEL"

# From the venv's parent, not this repo, and isolated: no cwd, no
# PYTHONPATH, no user site. Whatever imports as `qe` is the wheel.
echo "==> clean-env import"
( cd "$(dirname "$VENV")" && \
  EXPECT_COMMIT="$EXPECT_COMMIT" EXPECT_VERSION="$EXPECT_VERSION" VENV="$VENV" \
  "$VENV/bin/python" -I - <<'PY'
import importlib.metadata as md
import os
import pathlib
import qe

site = pathlib.Path(os.environ["VENV"]).resolve()
where = pathlib.Path(qe.__file__).resolve()
print("    qe from        ", where)
print("    package        ", md.version("quant-engine-py"))
print("    engine_version ", qe.engine_version)
print("    engine_commit  ", qe.engine_commit)
assert site in where.parents, f"qe imported from {where}, not the clean venv {site}"
assert qe.engine_version == os.environ["EXPECT_VERSION"], qe.engine_version
assert qe.engine_commit == os.environ["EXPECT_COMMIT"], qe.engine_commit
assert qe._submodule_head() is None, "an installed wheel found a source tree to compare against"
PY
)

echo "==> test suite against the installed wheel"
( cd "$(dirname "$VENV")" && \
  QE_RUN="$QE_RUN" QE_REQUIRE_QE_RUN=1 \
  "$VENV/bin/python" -I -m unittest discover -s "$HERE/tests" -t "$HERE/tests" -v )

echo "VERIFIED $(basename "$WHEEL") against qe_run at ${EXPECT_COMMIT:0:12}"
