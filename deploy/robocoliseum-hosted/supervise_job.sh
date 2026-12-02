#!/bin/bash
# Route supervisor for the hosted agents of one job (operator host).
#   supervise_job.sh <JOB uuid> <TAG> [ROUTES=primary,relay1,relay2]
#     ROUTES                           route labels in order of preference (lower-case letters, digits and _, as in
#                                      start_job.sh): route <label> takes its base URL from <LABEL>_BASE_URL and its
#                                      key from <LABEL>_API_KEY of the operator profile (primary: OPENAI_API_KEY)
#   env AURIGA_PYTHON (required)       the interpreter of the pinned Auriga environment (route probes)
#   env AURIGA_CHECKOUT (required)     an Auriga checkout whose route_health and submission config the probes use
#   env AURIGA_HOSTED_DIR (default ~/hosted)  the agents' host directory of start_job.sh (absolute, no white space):
#                                      <route>.key files, job-<JOB>/agent-<i>/ and this supervisor's log
#                                      supervise-<JOB>.log; its file system needs MIN_FREE_GB (default 30) GB free
#                                      for a restart
#   env <LABEL>_BASE_URL (RELAY1_BASE_URL, PRIMARY_BASE_URL, RELAY2_BASE_URL ...)  the base URL of each route; a
#                                      listed route without it is treated as down, like one without a key
#   env FAILOVER_ROUTES=relay2,primary alternates given to every (re)started agent (AURIGA_FAILOVER_ROUTES, with
#                                      /job/failover-<route>.key); empty (default): no in-episode failover
#   env ALERT_INTERVAL_S=120 ALERT_UNAVAILABLE=3 ALERT_FAILURES=6
#   env AGENT_ARGS="--mujoco-timeout-s-per-row 2.5"  further agent flags of every restarted agent (word-split, flags
#                                      only); give the same value as to start_job.sh, or a restart drops them
#
# A job runs under one supervisor at a time.
#
# Exited agents (every 60 s): exit 3 (model route down, agent paused itself) or exit 1 (agent failure):
#   probe the routes in order and restart that agent on the first one that serves the episodes' model; all down ->
#   wait (60 s doubling to 30 min) and probe again; exit 1 restarts capped at 5 per agent; exit 0 (drain), 2 (dial
#   refused) or 130 are never restarted.
# Running agents (every ALERT_INTERVAL_S): ALERT ONLY. The agent's log since the last scan is counted for
#   hosted_policy_unavailable replies, MODEL_ROUTE_DOWN / MODEL_SILENT warnings, model call failures and
#   MODEL_ROUTE_SWITCHED lines (in-episode failover). Above ALERT_UNAVAILABLE unavailable replies or ALERT_FAILURES
#   failures in one interval an ALERT line is written to the log. A running container, its files and its keys are
#   never touched: route switching inside a running agent is the episodes' own (model.route_failover).
set -uo pipefail
[ $# -ge 2 ] || { awk 'NR > 1 && /^set -/ {exit} NR > 1' "$0" >&2; exit 64; }
JOB=$1; TAG=$2; IFS=, read -ra ROUTES <<< "${3:-primary,relay1,relay2}"
IFS=, read -ra FAILOVER <<< "${FAILOVER_ROUTES:-}"
read -ra EXTRA <<< "${AGENT_ARGS:-}"
ALERT_INTERVAL_S=${ALERT_INTERVAL_S:-120}; ALERT_UNAVAILABLE=${ALERT_UNAVAILABLE:-3}; ALERT_FAILURES=${ALERT_FAILURES:-6}
PY=${AURIGA_PYTHON:?set AURIGA_PYTHON to the Auriga environment interpreter}
W=${AURIGA_CHECKOUT:?set AURIGA_CHECKOUT to the Auriga checkout the route probes run from}
H=${AURIGA_HOSTED_DIR:-$HOME/hosted}
for p in "$PY" "$W" "$H"; do case "$p" in /*) ;; *) echo "AURIGA_PYTHON, AURIGA_CHECKOUT and AURIGA_HOSTED_DIR must be absolute: $p" >&2; exit 64;; esac; done
case "$H" in *[[:space:]]*) echo "AURIGA_HOSTED_DIR must not contain white space: $H" >&2; exit 64;; esac
mkdir -p "$H"
LOG=$H/supervise-$JOB.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
profile_value() { bash -ic "printf %s \"\${$1}\" >&3" 3>&1 >/dev/null 2>&1 </dev/null; }
route_vars() {  # route label -> "ENDPOINT_VAR KEY_VAR" (<LABEL>_BASE_URL <LABEL>_API_KEY; primary: OPENAI_API_KEY)
  case "$1" in ''|[!a-z]*|*[!a-z0-9_]*) return 1;; esac
  local upper
  upper=$(printf %s "$1" | tr '[:lower:]' '[:upper:]')
  if [ "$1" = primary ]; then echo "${upper}_BASE_URL OPENAI_API_KEY"; else echo "${upper}_BASE_URL ${upper}_API_KEY"; fi
}
route_env() {  # sets KEY_VAR ENDPOINT_VAR BASE; fails for a label that is not one
  local vars
  vars=$(route_vars "$1") || return 1
  read -r ENDPOINT_VAR KEY_VAR <<< "$vars"
  BASE=${!ENDPOINT_VAR:-}
}
for r in "${ROUTES[@]}" "${FAILOVER[@]}"; do   # one 0600 key file per route, never printed
  [ -n "$r" ] || continue
  route_env "$r" || { log "unknown route $r"; exit 64; }; K=$H/$r.key
  if [ -z "$BASE" ]; then   # like a route without a key: listed, but probe() reports it down
    echo "warning: $ENDPOINT_VAR is not set; route $r is treated as down" >&2; log "route $r: $ENDPOINT_VAR is not set"
  fi
  ( umask 077; profile_value "$KEY_VAR" > "$K.tmp" || true ); [ -s "$K.tmp" ] && { chmod 600 "$K.tmp"; mv -f "$K.tmp" "$K"; } || rm -f "$K.tmp"
done
probe() { route_env $1; [ -s $H/$1.key ] && [ -n "$BASE" ] || return 1
  (cd $W && PYTHONPATH=$W timeout 120 $PY -m auriga.apps.robocoliseum_hosted.route_health --base "$BASE" \
     --key-file $H/$1.key --config configs/robocoliseum-submission-s2.json >> "$LOG" 2>&1); }
failover_args() {  # -e flags and key installs for the alternates of an agent on route $1 (directory $2)
  # Every configured alternate is given, also one whose probe fails now: the agent probes its alternates itself
  # while its own route is down and starts episodes only on one that serves (HostedBackend.failover_start), and an
  # episode never switches to a route it found down (RouteFailover). The probe here is logged for the operator.
  FARGS=(); local list=() r
  for r in "${FAILOVER[@]}"; do
    [ -n "$r" ] && [ "$r" != "$1" ] && [ -s $H/$r.key ] || continue
    probe "$r" && log "failover route $r serves" || log "failover route $r probe failed (given anyway; the agent gates it)"
    route_env "$r"; [ -n "$BASE" ] || continue
    install -m 600 $H/$r.key $2/job/failover-$r.key
    FARGS+=(-e "$ENDPOINT_VAR=$BASE"); list+=("$r")
  done
  [ ${#list[@]} -gt 0 ] && FARGS+=(-e "AURIGA_FAILOVER_ROUTES=$(IFS=,; echo "${list[*]}")")
}
scan_running() {  # alert only
  local n=$1 since=$2 text unavailable failures switched
  text=$(docker logs --since "$since" "$n" 2>&1 | grep -v -i "token\|key" || true)
  unavailable=$(grep -c "hosted_policy_unavailable" <<< "$text" || true)
  failures=$(grep -c -E "MODEL_ROUTE_DOWN|MODEL_SILENT|model_call_failed|model_transport_blocked|probe failed" <<< "$text" || true)
  switched=$(grep -c "MODEL_ROUTE_SWITCHED" <<< "$text" || true)
  [ "${switched:-0}" -gt 0 ] && log "agent ${n##*-}: $switched in-episode route switch(es) since $since"
  if [ "${unavailable:-0}" -gt "$ALERT_UNAVAILABLE" ] || [ "${failures:-0}" -gt "$ALERT_FAILURES" ]; then
    log "ALERT agent ${n##*-}: hosted_policy_unavailable=$unavailable failures=$failures since $since (running; not restarted)"
  fi
}
declare -A FAILS WAIT
log "supervisor start job=$JOB tag=$TAG routes=${ROUTES[*]} failover=${FAILOVER[*]:-none} agent_args=${EXTRA[*]:-none}"
last_scan=$(date -u +%FT%TZ); last_scan_s=$(date +%s)
while :; do
  names=$(docker ps -a --format '{{.Names}}' | grep -E "^auriga-hosted-job${JOB}-[0-9]+\$" || true)
  [ -z "$names" ] && { log "no agent containers; exit"; exit 0; }
  alive=0; now_s=$(date +%s); scan=0
  [ $(( now_s - last_scan_s )) -ge "$ALERT_INTERVAL_S" ] && scan=1
  for n in $names; do
    st=$(docker inspect -f '{{.State.Status}} {{.State.ExitCode}}' $n); s=${st% *}; code=${st#* }
    if [ "$s" = running ]; then alive=1; [ $scan = 1 ] && scan_running "$n" "$last_scan"; continue; fi
    [ "$s" = exited ] || continue
    case "$code" in 3|1) ;; *) continue;; esac
    alive=1
    i=${n##*-}
    if [ "$code" = 1 ]; then FAILS[$i]=$(( ${FAILS[$i]:-0} + 1 )); [ ${FAILS[$i]} -gt 5 ] && { log "agent $i exit 1 more than 5 times; left stopped"; continue; }; fi
    now=$(date +%s); [ "${WAIT[$i.next]:-0}" -gt "$now" ] && continue
    avail=$(df -B1G --output=avail $H | tail -1 | tr -d ' ')
    if [ "${avail:-0}" -lt ${MIN_FREE_GB:-30} ]; then log "agent $i (exit $code): only ${avail}G free on $H (< ${MIN_FREE_GB:-30}G); not restarting"; continue; fi
    chosen=
    for r in "${ROUTES[@]}"; do if probe $r; then chosen=$r; break; fi; log "agent $i: route $r probe failed"; done
    if [ -z "$chosen" ]; then
      w=$(( ${WAIT[$i]:-30} * 2 )); [ $w -gt 1800 ] && w=1800; WAIT[$i]=$w; WAIT[$i.next]=$(( now + w ))
      log "agent $i (exit $code): all routes down; next try in ${w}s"; continue
    fi
    WAIT[$i]=30; WAIT[$i.next]=0
    J=$H/job-$JOB/agent-$i
    [ -n "$(ls -A $J/runs 2>/dev/null)" ] && mv $J/runs $J/runs-before-$(date +%Y%m%dT%H%M%S); mkdir -p $J/runs
    failover_args "$chosen" "$J"
    route_env $chosen
    install -m 600 $H/$chosen.key $J/job/model.key; chmod 600 $J/job/* 2>/dev/null || true
    docker logs --tail 40 $n > $J/exit-$(date +%Y%m%dT%H%M%S)-code$code.log 2>&1
    docker rm $n >/dev/null
    docker run -d --name $n --restart no \
      --network host --init --user "$(id -u):$(id -g)" --read-only \
      --tmpfs /tmp:rw,exec,mode=1777,size=4g --tmpfs /home/auriga:rw,exec,mode=1777,size=1g \
      --cap-drop ALL --security-opt no-new-privileges \
      -e AURIGA_MODEL_ROUTE=$chosen -e $ENDPOINT_VAR=$BASE "${FARGS[@]}" \
      -e AURIGA_SLOT=auriga_$i -e AURIGA_PORT=$((47900 + 100 * i)) \
      -v $J/job:/job -v $J/runs:/runs -v $J/ids:/ids -v $J/replay:/replay auriga-rc-hosted:$TAG \
      agent --replay-export unix:///replay/collector.sock --replay-thumbnails ${REPLAY_THUMBNAILS:-first} "${EXTRA[@]}" >/dev/null \
      && log "agent $i restarted on route $chosen (previous exit $code; failover ${FARGS[*]:+on})" \
      || log "agent $i restart on $chosen FAILED"
  done
  [ $scan = 1 ] && { last_scan=$(date -u +%FT%TZ); last_scan_s=$now_s; }
  [ $alive = 0 ] && { log "all agents ended (drain/refused); exit"; exit 0; }
  sleep 60
done
