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
  for _ in $(seq 1 90); do curl -fsS localhost:$PORT/health 2>/dev/null && { echo; return; }; sleep 1; done
  docker logs $NAME; echo "the service did not start"; exit 1
}
check() {   # claim, python condition on the answer "a"
  curl -fsS localhost:$PORT/verify -H 'content-type: application/json' -d "{\"claim\": \"$1\"}" |
    "$PY" -c "import json,sys; a=json.load(sys.stdin); print(a['status'], a['label'], a['source'] and a['source']['title'][:60]); assert $2"
}

echo "1) SciFact library"
start
check "ALDH1 expression is associated with poorer prognosis in breast cancer." "a['label']=='SUPPORT' and a['source']['sentences'][0]['text']==a['source']['abstract'][0]"
check "UNSEEN claim that makes the model cite a paper it was not shown" "a['status']=='not_checked' and a['label'] is None and a['source'] is None and 'unusable answer twice' in a['reason']"

echo "2) your own library: three text files, then a fourth"
mkdir "$WORK/papers"; chmod 755 "$WORK"
for i in 1 2 3; do printf 'Paper %s\nThis is result %s, e.g. a small one. It is stable.\n' $i $i > "$WORK/papers/p$i.txt"; done
for n in 3 4; do
  [ $n = 4 ] && printf 'Paper 4\nBananas are yellow. They grow on plants.\n' > "$WORK/papers/p4.txt"
  "$PY" scripts/build_corpus.py "$WORK/papers" -o "$WORK/library.jsonl"; chmod 644 "$WORK/library.jsonl"
  start -v "$WORK/library.jsonl:/data/library.jsonl:ro" -e SCICHECK_CORPUS=/data/library.jsonl
  curl -fsS localhost:$PORT/health | grep -q "\"papers\":$n,"
done
check "Bananas are yellow" "a['source']['title']=='Paper 4' and a['source']['sentences'][0]['text']=='Bananas are yellow.'"
echo "all container checks passed"
