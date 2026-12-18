#!/usr/bin/env bash
# Run jobs on the ERAU Vega cluster (Torque/PBS). Needs the ERAU VPN.
#
# A job runs from a clone of one commit, so its result is tied to a git SHA.
# The commit goes to Vega as a git bundle, so no push to GitHub is needed.
#
# Usage (from the repo top level):
#   tools/vega.sh run <name> <queue> <walltime> <ppn> <command...>
#                                     bundle HEAD, write the PBS script, qsub
#   tools/vega.sh status [name]       qstat, plus state and last log line
#   tools/vega.sh log <name> [lines]  tail of the job log
#   tools/vega.sh fetch <name>        copy the run directory to runs/<name>
#
# Env for run: VEGA_NODE=cn01 pins the job to one node. VEGA_DRYRUN=1 prints
# the PBS script and exits without contacting Vega.
#
# Vega layout:
#   ~/ep505-runs/<name>/  src/ (clone at SHA), <name>.pbs, log.txt, meta.txt,
#                         pbs.log, exit_code (written when the job ends)
#   ~/.venvs/ep505        Python 3.12 env (numpy 2.3.5)
set -euo pipefail

HOST=malarchr@vegaln1.erau.edu
RUNS=/home2/malarchr/ep505-runs
# A login takes about 60 s. One master connection lives 10 minutes, and
# later ssh, scp, and rsync calls reuse it.
OPTS=(-o BatchMode=yes -o ConnectTimeout=60 -o ControlMaster=auto
      -o "ControlPath=$HOME/.ssh/cm-vega-%C" -o ControlPersist=600)
SSH=(timeout 300 ssh "${OPTS[@]}" "$HOST")

die() { echo "vega.sh: $*" >&2; exit 1; }

cmd=${1:-}
[[ -n $cmd ]] || die "usage: tools/vega.sh run|status|log|fetch ..."
shift

case $cmd in
run)
    [[ $# -ge 5 ]] || die "usage: tools/vega.sh run <name> <queue> <walltime> <ppn> <command...>"
    name=$1 queue=$2 wall=$3 ppn=$4
    shift 4
    [[ $name =~ ^[A-Za-z0-9._-]+$ ]] || die "bad run name: $name"
    [[ $queue =~ ^(shortq|normalq|longq)$ ]] || die "queue must be shortq, normalq, or longq"
    [[ $wall =~ ^[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]] || die "walltime must be HH:MM:SS"
    [[ $ppn =~ ^[0-9]+$ ]] && (( ppn >= 1 && ppn <= 192 )) || die "ppn must be 1 to 192"
    [[ -z ${VEGA_NODE:-} || $VEGA_NODE =~ ^cn[0-9]{2}$ ]] || die "VEGA_NODE must look like cn01"
    [[ -z $(git status --porcelain) ]] || die "working tree is dirty. Commit first."
    sha=$(git rev-parse HEAD)
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    git bundle create -q "$tmp/src.bundle" HEAD
    job=$(printf '%q ' "$@")
    dir=$RUNS/$name
    {
        echo '#!/bin/bash'
        echo "#PBS -N ep505-$name"
        echo "#PBS -q $queue"
        echo "#PBS -l nodes=${VEGA_NODE:-1}:ppn=$ppn"
        echo "#PBS -l walltime=$wall"
        echo '#PBS -j oe'
        echo "#PBS -o $dir/pbs.log"
        echo 'set -euo pipefail'
        echo "cd $dir/src"
        echo 'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1'
        echo 'export PATH=$HOME/.venvs/ep505/bin:$PATH'
        echo "{ echo \"pbs_jobid: \$PBS_JOBID\"; echo \"host: \$(hostname)\"; echo \"start: \$(date -Is)\"; } >> $dir/meta.txt"
        echo 'set +e'
        echo "$job > $dir/log.txt 2>&1"
        echo 'rc=$?'
        echo 'set -e'
        echo "echo \"end: \$(date -Is)\" >> $dir/meta.txt"
        echo "echo \$rc > $dir/exit_code"
    } > "$tmp/$name.pbs"
    if [[ -n ${VEGA_DRYRUN:-} ]]; then cat "$tmp/$name.pbs"; exit 0; fi
    "${SSH[@]}" "test ! -e $dir && mkdir -p $dir" || die "run dir exists on Vega: $dir"
    timeout 600 scp -q "${OPTS[@]}" "$tmp/src.bundle" "$tmp/$name.pbs" "$HOST:$dir/"
    "${SSH[@]}" bash -s -- "$dir" "$name" "$sha" "$queue" "$wall" "$ppn" "$(printf %q "$job")" <<'REMOTE'
set -euo pipefail
dir=$1; name=$2; sha=$3; queue=$4; wall=$5; ppn=$6; job=$7
git clone -q "$dir/src.bundle" "$dir/src"
git -C "$dir/src" checkout -q "$sha"
rm "$dir/src.bundle"
py=$("$HOME/.venvs/ep505/bin/python" -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')
{
  echo "name: $name"
  echo "sha: $sha"
  echo "command: $job"
  echo "python: $py"
  echo "qsub: qsub $dir/$name.pbs (queue $queue, ppn $ppn, walltime $wall)"
} > "$dir/meta.txt"
jid=$(qsub "$dir/$name.pbs")
echo "submitted: $jid" >> "$dir/meta.txt"
echo "submitted $name at ${sha:0:7} as $jid"
REMOTE
    ;;
status)
    "${SSH[@]}" bash -s -- "${1:-}" <<'REMOTE'
set -uo pipefail
qstat -u "$USER" 2>/dev/null | tail -n +6
cd /home2/malarchr/ep505-runs
for d in ${1:-*}; do
  [[ -d $d ]] || continue
  if [[ -f $d/exit_code ]]; then st="done exit=$(cat "$d/exit_code")"
  elif grep -q '^start' "$d/meta.txt" 2>/dev/null; then st=running
  else st=queued; fi
  printf '%-24s %-14s %s\n' "$d" "$st" "$(tail -n 1 "$d/log.txt" 2>/dev/null)"
done
REMOTE
    ;;
log)
    [[ $# -ge 1 ]] || die "usage: tools/vega.sh log <name> [lines]"
    "${SSH[@]}" "tail -n ${2:-40} $RUNS/$1/log.txt"
    ;;
fetch)
    [[ $# -eq 1 ]] || die "usage: tools/vega.sh fetch <name>"
    mkdir -p runs
    timeout 1800 rsync -a -e "ssh ${OPTS[*]}" --exclude src/.git "$HOST:$RUNS/$1/" "runs/$1/"
    echo "fetched runs/$1"
    ;;
*)
    die "unknown verb: $cmd"
    ;;
esac
