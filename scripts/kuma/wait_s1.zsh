#!/bin/zsh
# Wait until job 5234935 has left the queue (max 3 h). A failed ssh never counts as "finished".
for i in {1..36}; do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 kuma 'echo REACHED; squeue -h -j 5234935 2>/dev/null' 2>/dev/null)
  if [[ "$out" == *REACHED* && "$(print -r -- "$out" | grep -c 5234935)" == 0 ]]; then break; fi
  sleep 300
done
ssh -o BatchMode=yes kuma 'date "+%H:%M"; sacct -j 5234935 -X --format=JobID,State,Elapsed,ExitCode | tail -1; tail -4 ~/acras/logs/acras-r54-s1b-5234935.out' 2>&1 | grep -v -E "SCITAS EPFL|Authorized use|scitas-doc"
