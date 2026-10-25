#!/bin/zsh
# Benchmarks: the sermon clip end to end with each translator tier and voice.
cd "${0:A:h}/.."
CLIP=${CLIP:-$HOME/Movies/My_Clip_7.mp4}
run() { name=$1; shift; .venv/bin/python main.py --file "$CLIP" --exit-when-done --port 8091 \
  --session-dir sessions/bench --session-name $name --bench-json bench/$name.json "$@" > bench/$name.log 2>&1; echo "$name exit $?"; }
run medium_kokoro --translator llm --llm-tier medium --tts kokoro
run small_kokoro  --translator llm --llm-tier small --tts kokoro
run opus_kokoro   --translator opus --tts kokoro
run medium_voxtral --translator llm --llm-tier medium --tts voxtral
