#!/usr/bin/env bash
# usage: DATASET=.. METHOD=.. BLOCK_SIZE=.. COMPRESS_FRAMES=.. EXP_TAG=.. JOBNAME=.. TLIMIT=.. [NARRAY=2] [DEP=..] submit_one.sh <eval args>
set -euo pipefail
ROOT=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/kivi-main
cd $ROOT
[[ $(git rev-parse HEAD) == 66680859b98ec516ab1bd53414efae93982a674c ]] || { echo "HEAD not 6668085" >&2; exit 1; }
[[ -z $(git status --porcelain) ]] || { echo "dirty tree" >&2; exit 1; }
export PYTHON_BIN=/data/dlehddnjs245/projects/InfiniPot-V/.claude/worktrees/videomme-paper-repro/.venv/bin/python
export MODEL=Qwen/Qwen2-VL-7B-Instruct MAX_FRAMES=768 OUTPUT_DIR=results/ovu DATASET METHOD BLOCK_SIZE COMPRESS_FRAMES EXP_TAG
NARRAY=${NARRAY:-2}
cmd=(sbatch --parsable -p batch_ugrad --array=0-$((NARRAY-1)) --ntasks=4 --mem-per-cpu=6G -J "$JOBNAME" -t "$TLIMIT" --export=ALL)
[[ -n ${DEP:-} ]] && cmd+=(--dependency=$DEP)
cmd+=(scripts/eval_ovu_slurm.sbatch "$@")
RUN_DIR=$OUTPUT_DIR/${MODEL##*/}/$EXP_TAG
[[ -e $RUN_DIR ]] && { echo "$RUN_DIR exists" >&2; exit 1; }
mkdir -p $RUN_DIR logs
git status --porcelain > $RUN_DIR/git_status.txt
jid=$("${cmd[@]}")
"$PYTHON_BIN" - "$RUN_DIR" "$jid" "${cmd[*]}" "$@" <<"PY"
import json,os,sys,subprocess
d,jid,cmd,*args=sys.argv[1:]
m=dict(job_id=jid,sbatch=cmd,eval_args=args,git_head=subprocess.check_output(["git","rev-parse","HEAD"]).decode().strip(),
 git_status_porcelain=open(d+"/git_status.txt").read(),
 env={k:os.environ[k] for k in "MODEL DATASET METHOD BLOCK_SIZE COMPRESS_FRAMES MAX_FRAMES OUTPUT_DIR EXP_TAG PYTHON_BIN".split()},
 note="low_mem_prefill on = KIVI runs (auto -> on for kv_bits<16); seed/prompt/scoring = code defaults at 6668085")
json.dump(m,open(d+"/run_meta.json","w"),indent=1)
PY
echo $jid
