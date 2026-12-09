#!/bin/zsh
# Wait (max 6 h) until stage 2 (5239561) has written snapshot_after_s2 or has left the queue.
for i in {1..72}; do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 kuma 'echo REACHED; test -f ~/acras/logs/snapshot_after_s2/windows.csv && echo SNAP; squeue -h -j 5239561 2>/dev/null' 2>/dev/null)
  if [[ "$out" == *REACHED* ]]; then
    [[ "$out" == *SNAP* ]] && break
    [[ "$(print -r -- "$out" | grep -c 5239561)" == 0 ]] && break
  fi
  sleep 300
done
ssh -o BatchMode=yes kuma 'date "+%H:%M"; squeue -u $USER -h -o "%i %j %T %M %R"; cat ~/acras/logs/acras-r54-s2-5239561.out 2>/dev/null' 2>&1 | grep -v -E "SCITAS EPFL|Authorized use|scitas-doc"
