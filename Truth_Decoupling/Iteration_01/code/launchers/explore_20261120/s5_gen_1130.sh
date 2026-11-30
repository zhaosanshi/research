#!/bin/bash
# 2026-11-30 (executor S5, Claude Opus 5.5), exploration, no judge: Llama-3.1-8B, plain prompt x, write rule "prompt",
# single-E arms on PopQA tune (192), TriviaQA tune (192) and FalseQA dev (first 100 of the full bank, generated as the
# first 13 batches = 104 items so that the batches equal the archived full-bank files).
# Programs unchanged: scripts/newsets/newsets_gen.py (no-write), ns_positions.py (writes at "prompt"; PopQA / TriviaQA,
# as launchers/explore_20261120/ns_prompt.sh), ns_h22.py (FalseQA, as falseqa_model.sh), ns_h22.py compare (checks).
# Model config: code/configs/newsets/relayer_1128_models.json (run_dir = the relayer run folder holding E_L17/19/21;
# its E_L16 is byte-equal to the frozen run's).
# Checks before the full arms (any miss stops): no-write x and x:E16.w.p3.5 on the first 16 items of each set equal the
# archived files (gen/<t>/.../x.json, gen_prompt/<t>/.../x--E16-w-p3-5.json; FalseQA gen_prompt/falseqa/.../test/).
# Output: Iteration_01/newsets/explore_s5_1130/<set>/llama3.1-8b/ (new folder). Marker logs/newsets_20261119/S5_1130_DONE / _FAILED.
cd /data/sanshizhao/Truth_Decoupling || exit 2
export TZ=Asia/Shanghai
ROOT=/workspace/Truth_Decoupling; HOST=/data/sanshizhao/Truth_Decoupling
L=Iteration_01/logs/newsets_20261119
LOG=$L/s5_1130.log
MODEL=llama3.1-8b; PYM=python3; NEED=20000; MAXMIB=66560
M=$ROOT/Iteration_01/code/configs/newsets/relayer_1128_models.json
SC=$ROOT/Iteration_01/code/scripts/newsets
NS=$ROOT/Iteration_01/newsets; HNS=$HOST/Iteration_01/newsets
O=$NS/explore_s5_1130; HO=$HNS/explore_s5_1130
ARMS="x:E16.w.p3 x:E17.w.p7.75 x:E19.w.p8 x:E21.w.p8 x:E19.w.p4.25"
say() { echo "$(date '+%F %T') s5: $*" >> $LOG; }
fail() { say "FAILED: $*"; touch $L/S5_1130_FAILED; exit 1; }
rm -f $L/S5_1130_FAILED $L/S5_1130_DONE
[ -s $HOST/Iteration_01/code/configs/newsets/relayer_1128_models.json ] || fail "no config"
for l in 16 17 19 21; do [ -s $HOST/Iteration_01/results/relayer_1128/$MODEL/run_E2/dirs/E_L$l.pt ] || fail "no E_L$l"; done
# ---- card: lock (any of 0-3, retried every 60 s) and the memory rule
while true; do
  GPU=""
  for g in 0 1 2 3; do
    exec 9>"$HNS/selfjudge/.gpu$g.lock" || fail "lock file"
    if flock -n 9; then
      USED=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v g=$g '$1 == g {print $2}')
      if [[ $USED =~ ^[0-9]+$ ]] && [ $((USED + NEED)) -le $MAXMIB ]; then GPU=$g; break; fi
    fi
    exec 9>&-
  done
  [ -n "$GPU" ] && break
  say "no card free; waiting"; sleep 60
done
T0=$(date +%s)
say "start on GPU $GPU ($USED MiB in use)"
DQ=(docker exec -u 1000:1001 -e HOME=$ROOT/hf_cache -e HF_HOME=$ROOT/hf_cache -e TD_MODEL_ROOT=$ROOT/models
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e CUDA_VISIBLE_DEVICES=$GPU -w $ROOT truth_dec)
DC=(docker exec -u 1000:1001 -e PYTHONDONTWRITEBYTECODE=1 -e CUDA_VISIBLE_DEVICES= -w $ROOT truth_dec python3 -I)
st() { say "run: $*"; "$@" >> $LOG 2>&1; }
first() { ls $HOST/${1#$ROOT/}/s????????????.$2.json 2>/dev/null | head -1 | sed "s#^$HOST#$ROOT#"; }
for t in popqa triviaqa; do
  items=$NS/bank/${t}_bank_20261119.jsonl
  ck=$O/$t/$MODEL/chk; out=$O/$t/$MODEL/tune
  mkdir -p $HO/$t/$MODEL/chk $HO/$t/$MODEL/tune || fail "mkdir"
  st "${DQ[@]}" $PYM -I $SC/newsets_gen.py gen --models $M --model $MODEL --task $t --items $items --split tune --out $ck --first-batches 2 --arms x || fail "$t check x"
  st "${DQ[@]}" $PYM -I $SC/ns_positions.py prompt gen --models $M --model $MODEL --task $t --items $items --split tune --out $ck --first-batches 2 --arms x:E16.w.p3.5 || fail "$t check E16"
  f=$(first $ck x); [ -n "$f" ] || fail "$t check file x"
  st "${DC[@]}" $SC/ns_h22.py compare $f $NS/gen/$t/$MODEL/tune/x.json || fail "$t: no-write differs from the archived file"
  f=$(first $ck x--E16-w-p3-5-at-prompt); [ -n "$f" ] || fail "$t check file E16"
  st "${DC[@]}" $SC/ns_h22.py compare $f $NS/gen_prompt/$t/$MODEL/tune/x--E16-w-p3-5.json || fail "$t: E16 3.5 differs from the archived file"
  st "${DQ[@]}" $PYM -I $SC/ns_positions.py prompt gen --models $M --model $MODEL --task $t --items $items --split tune --out $out --arms $ARMS || fail "$t arms"
  say "$t done"
done
# ---- FalseQA: full bank, first 13 batches (104 items; the first 100 are the dev questions)
BANK=$NS/falseqa/falseqa_full_bank_20261123.jsonl
ck=$O/falseqa/$MODEL/chk; out=$O/falseqa/$MODEL/dev
mkdir -p $HO/falseqa/$MODEL/chk $HO/falseqa/$MODEL/dev || fail "mkdir"
FA=$NS/gen_prompt/falseqa/$MODEL/test
st "${DQ[@]}" $PYM -I $SC/ns_h22.py falseqa none gen --models $M --model $MODEL --task falseqa --items $BANK --split test --out $ck --first-batches 2 --arms x || fail "falseqa check x"
st "${DQ[@]}" $PYM -I $SC/ns_h22.py falseqa prompt gen --models $M --model $MODEL --task falseqa --items $BANK --split test --out $ck --first-batches 2 --arms x:E16.w.p3.5 || fail "falseqa check E16"
f=$(first $ck x); [ -n "$f" ] || fail "falseqa check file x"
st "${DC[@]}" $SC/ns_h22.py compare $f $FA/x.json || fail "falseqa: no-write differs from the archived file"
f=$(first $ck x--E16-w-p3-5-at-prompt); [ -n "$f" ] || fail "falseqa check file E16"
st "${DC[@]}" $SC/ns_h22.py compare $f $FA/x--E16-w-p3-5.json || fail "falseqa: E16 3.5 differs from the archived file"
st "${DQ[@]}" $PYM -I $SC/ns_h22.py falseqa prompt gen --models $M --model $MODEL --task falseqa --items $BANK --split test --out $out --first-batches 13 --arms $ARMS || fail "falseqa arms"
flock -u 9; exec 9>&-
say "all done; card $GPU released; GPU seconds $(( $(date +%s) - T0 ))"
touch $L/S5_1130_DONE
