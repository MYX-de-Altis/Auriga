#!/usr/bin/env bash
# Container entry point: one hosted agent (python -m auriga.apps.robocoliseum_hosted) behind --host-file-guard.
#
#   agent [extra agent flags]   serve the job in /job/job.env with the model key in /job/model.key (default)
#   check [extra check flags]   render every served robot and run the host guard; dials nothing. It renders
#                               without the model route (no key in this container); the agent repeats the same
#                               check with the route before it dials
#   <command ...>               run that command instead (debugging)
#
# Mounts: /job (job.env, model.key: mode 0600, owned by the --user uid; the agent sets them to mode 0 while it
# runs and restores them at exit), /runs (session records), /ids (the official agent_id file, keeps the
# agent id across restarts of this container), optionally /replay (only the host collector's unix socket, for
# `agent --replay-export unix:///replay/collector.sock`; sealed like /job). Environment (none of it secret):
#   AURIGA_MODEL_ROUTE   label of the model route (default relay1): lower-case letters, digits and _, starting
#                        with a letter. Route <label> reads its base URL from <LABEL>_BASE_URL (the label upper-
#                        cased; set it with -e) and gives the episodes its key, read from model.key, as
#                        <LABEL>_API_KEY (--api-key-env), except primary, whose key variable is OPENAI_API_KEY:
#                        relay1 = RELAY1_BASE_URL + RELAY1_API_KEY, primary = PRIMARY_BASE_URL + OPENAI_API_KEY,
#                        relay2 = RELAY2_BASE_URL + RELAY2_API_KEY. Every route serves the config's model and effort
#                        (gpt-6.2-astra, high) over the Responses API, and the route probe tests exactly that.
#                        The label only selects these variables and is recorded (model_route); it changes nothing
#                        the episodes do
#   AURIGA_SLOT          agent slot (default auriga_0); AURIGA_PORT first loopback episode port (default 47900)
#   AURIGA_GPU           CUDA_VISIBLE_DEVICES of the episodes (default 0; IK is CPU only)
#   AURIGA_FAILOVER_ROUTES  optional, comma-separated alternate route labels in order (e.g. relay2,primary; default
#                        none: no in-episode failover). Each needs its base URL variable (-e) and its key in
#                        /job/failover-<route>.key (mode 0600); the agent passes --failover-route for each
set -euo pipefail
cd /opt/auriga
route_vars() {  # route label -> "ENDPOINT_VAR KEY_VAR" (<LABEL>_BASE_URL <LABEL>_API_KEY; primary: OPENAI_API_KEY)
  case "$1" in ''|[!a-z]*|*[!a-z0-9_]*) return 1;; esac
  local upper
  upper=$(printf %s "$1" | tr '[:lower:]' '[:upper:]')
  if [ "$1" = primary ]; then echo "${upper}_BASE_URL OPENAI_API_KEY"; else echo "${upper}_BASE_URL ${upper}_API_KEY"; fi
}
ROUTE="${AURIGA_MODEL_ROUTE:-relay1}"
vars=$(route_vars "$ROUTE") || {
  echo "AURIGA_MODEL_ROUTE must be a route label (lower-case letters, digits and _, e.g. relay1): $ROUTE" >&2; exit 64; }
read -r ENDPOINT_VAR KEY_VAR <<< "$vars"
COMMON=(--config configs/robocoliseum-submission-s2.json --profiles configs/robocoliseum-submission-s2-profiles.json
        --native-root /opt/genie-policy-root --runs-root /runs --slot "${AURIGA_SLOT:-auriga_0}"
        --port "${AURIGA_PORT:-47900}" --gpu "${AURIGA_GPU:-0}" --host-file-guard)
if [ "$(id -u)" = 0 ]; then
  echo "refusing to run as root: pass --user \"\$(id -u):\$(id -g)\" (the owner of the /job files)" >&2; exit 64
fi
FAILOVER=()
if [ -n "${AURIGA_FAILOVER_ROUTES:-}" ]; then
  IFS=, read -ra failover_routes <<< "$AURIGA_FAILOVER_ROUTES"
  for r in "${failover_routes[@]}"; do
    [ "$r" != "$ROUTE" ] || { echo "AURIGA_FAILOVER_ROUTES must not repeat AURIGA_MODEL_ROUTE ($r)" >&2; exit 64; }
    vars=$(route_vars "$r") || { echo "unknown failover route $r" >&2; exit 64; }
    read -r f_endpoint f_key <<< "$vars"
    [ -n "${!f_endpoint:-}" ] || { echo "failover route $r: set -e $f_endpoint=<model base URL>" >&2; exit 64; }
    FAILOVER+=(--failover-route "$r:$f_endpoint:$f_key:/job/failover-$r.key")
  done
fi
action="${1:-agent}"
[ $# -gt 0 ] && shift
case "$action" in
  agent)
    [ -n "${!ENDPOINT_VAR:-}" ] || { echo "set -e $ENDPOINT_VAR=<model base URL>" >&2; exit 64; }
    exec python -u -m auriga.apps.robocoliseum_hosted agent "${COMMON[@]}" --official-scripts /opt/official-scripts \
      --state-file /job/job.env --state-dir /ids --endpoint-env "$ENDPOINT_VAR" --api-key-env "$KEY_VAR" \
      --api-key-file /job/model.key --model-route "$ROUTE" "${FAILOVER[@]}" "$@";;
  check)
    exec python -u -m auriga.apps.robocoliseum_hosted check "${COMMON[@]}" "$@";;
  *)
    exec "$action" "$@";;
esac
