#!/bin/sh
# bootstrap.sh: set up a Mac for the companion code of The Self-Hosted LLM Handbook (Chapter 10).
#
# Repeatable where pins hold; Homebrew may still resolve missing dependencies. It avoids upgrading what is already
# installed (HOMEBREW_NO_AUTO_UPDATE and --no-upgrade), never edits shell start-up files, and writes an
# environment record at the end so that every later measurement can say what it ran on.
#
#   sh env/bootstrap.sh            # from the repository root (04-code/)
#   sh env/bootstrap.sh --models   # also download and verify the models in env/models.lock.json
#   sh env/bootstrap.sh --init-lock  # first machine only: resolve and write env/uv.lock (then commit it)
#
# Status: written for Apple silicon and macOS 26; NOT EXECUTED in the book's build environment (Lab 10.2).
set -eu

REPO=$(cd "$(dirname "$0")/.." && pwd)
LOG="$REPO/runs/env/bootstrap-$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p "$REPO/runs/env"
step() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$LOG"; }
die() { printf 'bootstrap: %s\n' "$*" >&2; exit 1; }

# 1. The machine. Apple silicon only: the Mac labs assume unified memory and Metal.
[ "$(uname -s)" = "Darwin" ] || die "this script is for macOS; Linux readers use 'uv sync' directly"
[ "$(uname -m)" = "arm64" ] || die "Apple silicon required (uname -m says $(uname -m))"
step "macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion)), $(sysctl -n hw.model), $(($(sysctl -n hw.memsize) / 1073741824)) GiB"

# 2. Homebrew. Its default prefix on Apple silicon is /opt/homebrew (S-0129). The script does not run
#    the installer itself: installing a package manager is a decision for the machine's owner.
BREW=/opt/homebrew/bin/brew
[ -x "$BREW" ] || die "Homebrew not found at $BREW; install it from https://brew.sh, then rerun"
eval "$("$BREW" shellenv)"
export HOMEBREW_NO_AUTO_UPDATE=1 HOMEBREW_NO_INSTALL_CLEANUP=1
step "$(brew --version | head -n 1)"
brew bundle install --no-upgrade --file="$REPO/env/Brewfile" >>"$LOG" 2>&1 || die "brew bundle failed; see $LOG"
brew bundle check --file="$REPO/env/Brewfile" >>"$LOG" 2>&1 || die "Brewfile not satisfied after install"

# 3. Python. uv installs the exact interpreter named in .python-version (a full patch version) and the
#    project's packages exactly as uv.lock records them. --locked fails instead of re-resolving.
command -v uv >/dev/null || die "uv missing after brew bundle"
PY=$(cat "$REPO/env/.python-version")
step "uv $(uv --version | cut -d' ' -f2); Python $PY"
uv python install "$PY" >>"$LOG" 2>&1
cd "$REPO/env"
if [ ! -f uv.lock ]; then
  [ "${1:-}" = "--init-lock" ] || die "env/uv.lock missing: pull the committed lock, or run once with --init-lock on the first machine"
  step "--init-lock: resolving once (commit the new env/uv.lock)"
  uv lock >>"$LOG" 2>&1
fi
uv sync --locked --extra mac --python "$PY" >>"$LOG" 2>&1 || die "uv sync --locked failed; the lock and pyproject.toml disagree"

# 4. Where models live. One cache per tool; this script only sets the hub cache if the user has not.
: "${HF_HOME:=$HOME/.cache/huggingface}"
export HF_HOME
AVAIL_GB=$(df -g "$HOME" | awk 'NR==2 {print $4}')
step "HF_HOME=$HF_HOME; ${AVAIL_GB} GB free on the home volume"
[ "$AVAIL_GB" -ge 60 ] || step "warning: under 60 GB free; one 30B-class model at 4 bits needs about 17 GB per copy"

# 5. Optional: models, by commit and hash.
if [ "${1:-}" = "--models" ]; then
  uv run --locked python "$REPO/env/pin_models.py" --download --lock "$REPO/env/models.lock.json" >>"$LOG" 2>&1 \
    || die "model download or hash check failed; see $LOG"
  step "models verified against env/models.lock.json"
fi

# 6. The environment record: what this machine is now, compared with env/env.lock.json.
REC="$REPO/runs/env/$(scutil --get LocalHostName 2>/dev/null || hostname)-$(date -u +%Y%m%d).json"
if uv run --locked python "$REPO/env/check_env.py" --record "$REC" --lock "$REPO/env/env.lock.json" >>"$LOG" 2>&1; then
  step "environment check passed"
else
  die "environment check failed; see $LOG"
fi
step "done; record written to $REC"
