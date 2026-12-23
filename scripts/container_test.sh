#!/bin/bash
# Start the image the way AWS Lambda does (read-only disk, unknown user, 2 GB) and check it
# end to end with a fake model. Same script on a laptop and in CI.   Usage: container_test.sh IMAGE
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE="${1:-scicheck}"; NAME=scicheck-test; PORT=8055; WORK="$(mktemp -d)"
PY="$([ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3)"
PYTHONPATH=src:tests "$PY" tests/fake_llm.py & FAKE=$!
trap 'kill $FAKE 2>/dev/null; docker rm -f $NAME >/dev/null 2>&1; rm -rf "$WORK"' EXIT

start() {   # extra docker options
  docker rm -f $NAME >/dev/null 2>&1 || true
  docker run -d --name $NAME -p $PORT:8000 --read-only --tmpfs /tmp:size=512m --memory 2g --user 993:990 \
    --cap-drop ALL --security-opt no-new-privileges --add-host=host.docker.internal:host-gateway \
    -e SCICHECK_API_KEY=test -e SCICHECK_BASE_URL=http://host.docker.internal:8099/v1 "$@" "$IMAGE" >/dev/null
  local began=$SECONDS
  for _ in $(seq 1 90); do
    curl -fsS localhost:$PORT/health 2>/dev/null && { echo "  (ready after about $((SECONDS - began)) s)"; return; }; sleep 1
  done
  docker logs $NAME; echo "the service did not start"; exit 1
}
ask() {     # path, claim, python condition on the reply "a"
  curl -fsS -w '\n%{time_total}' localhost:$PORT/$1 -H 'content-type: application/json' -d "{\"claim\": \"$2\"}" | "$PY" -c "
import json, sys
body, seconds = sys.stdin.read().rsplit('\n', 1)
a = json.loads(body)
print('  /$1', seconds, 's:', a.get('label', 'search only'), '|', a['claim'][:70])
assert $3, body[:1500]"
}
ALDH1="ALDH1 expression is associated with poorer prognosis in breast cancer."
COPIED="[s['text'] for s in a['source']['sentences']] == [a['source']['abstract'][s['number'] - 1] for s in a['source']['sentences']]"

echo "1) SciFact library"
start
echo "  the vectors of all sentences are in the image, so a search encodes only the claim"
docker exec $NAME python -c "from scicheck.pipeline import Pipeline; assert Pipeline.load()._vector_file().exists()"
ask find "$ALDH1" "len(a['sentences']) > 20 and sum(s['shown'] for s in a['sentences']) == 8 and a['above_floor']"
ask verify "$ALDH1" "a['label'] == 'SUPPORT' and a['calls'] > 0 and $COPIED"
echo "  far from every sentence: the model is not asked"
ask verify "The moon is made of cheese." "a['label'] == 'NOT_ENOUGH_INFO' and a['calls'] == 0"
echo "  the model names a sentence it was not shown"
ask verify "UNSEEN: $ALDH1" "a['status'] == 'not_checked' and a['label'] is None and a['source'] is None and 'unusable answer twice' in a['reason']"
docker stats --no-stream --format '  memory in use: {{.MemUsage}}' $NAME

echo "2) your own library: three text files, then a fourth"
mkdir "$WORK/papers"; chmod 755 "$WORK"
for i in 1 2 3; do printf 'Paper %s\nThis is result %s, e.g. a small one. It is stable.\n' $i $i > "$WORK/papers/p$i.txt"; done
for n in 3 4; do
  [ $n = 4 ] && printf 'Paper 4\nBananas are yellow. They grow on plants.\n' > "$WORK/papers/p4.txt"
  "$PY" scripts/build_corpus.py "$WORK/papers" -o "$WORK/library.jsonl"; chmod 644 "$WORK/library.jsonl"
  start -v "$WORK/library.jsonl:/data/library.jsonl:ro" -e SCICHECK_CORPUS=/data/library.jsonl
  curl -fsS localhost:$PORT/health | grep -q "\"papers\":$n,"
done
ask verify "Bananas are yellow" "a['source']['title'] == 'Paper 4' and a['source']['sentences'][0]['text'] == 'Bananas are yellow.'"
echo "all container checks passed"
