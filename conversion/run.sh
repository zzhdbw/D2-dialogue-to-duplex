#!/usr/bin/env bash
# Input paths are relative to the working directory. No downloads or WebUI.
set -euo pipefail
: "${BASE:?set BASE}" "${WORK:?set WORK}" "${LIBRI:?set LIBRI}" "${AVQA:?set AVQA}"
: "${INSTRUCT:?set INSTRUCT}" "${SODA:?set SODA}" "${KOKORO:?set KOKORO}" "${ONNX:?set ONNX}"
flags=()
split=data
mode=full
if [[ ${SMOKE:-0} == 1 ]]; then
  flags=(--smoke)
  split=mini
  mode=smoke
fi
mkdir -p "$WORK/$split"
exec 8>"$WORK/$split/job.lock"
flock -n 8 || exit 2
prepare_source() {
  python -Pu -m conversion.prepare --source "$1" --input "$2" --base "$BASE" --out "$WORK" --onnx "$ONNX" --kokoro "$KOKORO" "${flags[@]}"
}
train_stage() {
  local n=${GPUS:-1}
  local args=("$1" --base "$BASE" --data "$WORK/$split" --out "$WORK/run" "${flags[@]}")
  if [[ $n == 1 ]]; then
    python -Pu -m conversion.train "${args[@]}"
  else
    PYTHONSAFEPATH=1 python -P -m torch.distributed.run --master-addr=127.0.0.1 \
      --master-port="${MASTER_PORT:-29541}" --nproc-per-node="$n" --module conversion.train "${args[@]}"
  fi
}
case "${1:-all}" in
  prepare-dialogue)
    prepare_source instruct "$INSTRUCT"
    prepare_source soda "$SODA"
    ;;
  all|distill|joint)
    if [[ ${1:-all} != joint ]]; then
      python -P -m conversion.inventory --libri "$LIBRI" --avqa "$AVQA" --out "$WORK" "${flags[@]}"
      train_stage distill
    fi
    if [[ ${1:-all} != distill ]]; then
      prepare_source instruct "$INSTRUCT"
      prepare_source soda "$SODA"
      prepare_source avqa_joint "$AVQA"
      train_stage joint
      python -Pu -m conversion.check --base "$BASE" --output "$WORK/run/$mode" --sample "$WORK/$split/avqa_joint.jsonl"
    fi
    ;;
  *) exit 2 ;;
esac
