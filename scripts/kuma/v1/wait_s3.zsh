#!/bin/zsh
# Wait (max 12 h) until stage 3 (5245390) has finished more than N arm screens, or has left the
# queue. A failed ssh never counts. Usage: wait_s3.zsh N
N=${1:-0}
for i in {1..144}; do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 kuma 'echo REACHED; echo "SCREENS $(grep -c "done  18_screen" ~/acras/logs/acras-x22-5245390.out 2>/dev/null)"; squeue -h -j 5245390 2>/dev/null' 2>/dev/null)
  if [[ "$out" == *REACHED* ]]; then
    n=$(print -r -- "$out" | sed -n 's/^SCREENS \([0-9]*\).*/\1/p')
    (( ${n:-0} > N )) && break
    [[ "$(print -r -- "$out" | grep -c 5245390)" == 0 ]] && break
  fi
  sleep 300
done
ssh -o BatchMode=yes kuma 'date "+%H:%M"; squeue -u $USER -h -o "%i %j %T %M %R"; cat ~/acras/logs/acras-x22-5245390.out 2>/dev/null' 2>&1 | grep -v -E "SCITAS EPFL|Authorized use|scitas-doc|UserWarning|return torch"
