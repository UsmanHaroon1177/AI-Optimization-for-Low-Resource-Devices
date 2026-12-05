#!/bin/bash
# Deploys the newest commit on main to the Azure VM once its CI has passed (deploy/AZURE.md, "Updating").
#
#   sudo bash deploy/autodeploy.sh install   once: installs a systemd timer that runs "run" every 5 minutes and at boot
#   sudo bash deploy/autodeploy.sh run       check now (what the timer does)
#   sudo bash deploy/autodeploy.sh status    last deployed commit and the end of the log
#
# A deploy:
#   1. backs up the database;
#   2. fast-forwards to origin/main and pulls the LFS files;
#   3. applies the migrations in server/migrations not applied before, in name order;
#   4. builds the phone's symptom-text model if it is missing;
#   5. rebuilds and restarts the containers, then waits for them to be healthy.
# A commit whose CI failed is never deployed. A commit whose deploy failed is not retried; the next commit is.
# Log: /var/log/skinsense-autodeploy.log. State (deployed commit, applied migrations): /var/lib/skinsense-deploy.
#
# Everything is in functions and the last line calls main, so a deploy that pulls a new version of this file
# cannot change the script while it runs.

REPO=${SKINSENSE_REPO:-$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)}
STATE=/var/lib/skinsense-deploy
LOG=/var/log/skinsense-autodeploy.log
BACKUPS=/home/azureuser/backups
KEEP_BACKUPS=10
UNIT=skinsense-autodeploy

log() { echo "[$(date -u '+%F %T')] $*"; }
git_() { sudo -u "$(stat -c %U "$REPO")" git -C "$REPO" "$@"; }
compose() { (cd "$REPO/deploy" && docker compose -f docker-compose.azure.yml "$@"); }

# owner/name of the GitHub repository, from the origin URL
repo_slug() { git_ remote get-url origin | sed -E 's#(\.git)?/*$##; s#^.*github\.com[:/]##'; }

# success | pending | failure for the CI checks of a commit (public repository: no token needed)
ci_state() {
  curl -fsS --max-time 30 -H 'Accept: application/vnd.github+json' \
    "https://api.github.com/repos/$(repo_slug)/commits/$1/check-runs?per_page=100" |
    python3 -c '
import json, sys
runs = json.load(sys.stdin)["check_runs"]
if not runs or any(r["status"] != "completed" for r in runs):
    print("pending")
elif all(r["conclusion"] in ("success", "skipped", "neutral") for r in runs):
    print("success")
else:
    print("failure")' 2> /dev/null
}

backup_db() {
  mkdir -p "$BACKUPS"
  local file="$BACKUPS/auto-$(date -u +%Y%m%d-%H%M%S)-$(git_ rev-parse --short HEAD).sql.gz"
  compose exec -T db pg_dump -U skinsense skinsense | gzip > "$file"
  [ "$(zcat "$file" | wc -c)" -gt 10000 ] || { log "backup $file looks empty"; return 1; }
  chown -R "$(stat -c %U "$REPO")" "$BACKUPS"
  ls -1t "$BACKUPS"/auto-*.sql.gz | tail -n +$((KEEP_BACKUPS + 1)) | xargs -r rm -f
  log "database backed up to $file"
}

apply_migrations() {
  touch "$STATE/applied-migrations"
  local f name
  for f in "$REPO"/server/migrations/*.sql; do
    name=$(basename "$f")
    grep -qxF "$name" "$STATE/applied-migrations" && continue
    log "applying migration $name"
    compose exec -T db psql -v ON_ERROR_STOP=1 -q -U skinsense -d skinsense < "$f"
    echo "$name" >> "$STATE/applied-migrations"
  done
}

# The phone's copy of the symptom-text encoder is built, not stored in Git (deploy/AZURE.md, step 4).
build_phone_text_model() {
  local dir="$REPO/client/public/models/symptom-text-v1"
  [ -n "$(ls -A "$dir" 2>/dev/null)" ] && return 0
  log "building the phone's symptom-text model"
  (cd "$REPO/deploy" && docker build -q --target symptom-text-files --build-context inference=../inference -o "$dir" ../client)
  chown -R "$(stat -c %U "$REPO")" "$dir"
}

wait_healthy() {
  local i s
  for i in $(seq 1 60); do
    s=$(compose ps --format '{{.Service}} {{.Status}}')
    if grep -q '^api .*(healthy)' <<< "$s" && grep -q '^inference .*(healthy)' <<< "$s" &&
      grep -q '^edge Up' <<< "$s" && grep -q '^db .*(healthy)' <<< "$s"; then
      log "healthy: $(tr '\n' ';' <<< "$s")"
      return 0
    fi
    sleep 10
  done
  log "not healthy after 10 minutes: $(tr '\n' ';' <<< "$s")"
  return 1
}

deploy() {
  local target=$1 previous
  previous=$(git_ rev-parse HEAD)
  log "deploying $(git_ log --oneline -1 "$target")"
  backup_db
  git_ merge -q --ff-only "$target"
  git_ lfs pull
  apply_migrations
  build_phone_text_model
  if ! compose up -d --build --remove-orphans --quiet-pull > "$STATE/compose.out" 2>&1; then
    tail -n 40 "$STATE/compose.out"
    return 1
  fi
  # The Caddyfile is a mounted file: Compose does not notice it changed.
  if ! git_ diff --quiet "$previous" "$target" -- deploy/Caddyfile.azure; then
    log "Caddyfile changed; restarting edge"
    compose restart edge
  fi
  wait_healthy
  docker image prune -f > /dev/null
}

run() {
  mkdir -p "$STATE"
  exec 9> "$STATE/lock"
  flock -n 9 || exit 0 # a deploy is still running

  git_ fetch -q origin main
  local target deployed
  target=$(git_ rev-parse origin/main)
  deployed=$(cat "$STATE/deployed" 2>/dev/null || true)
  [ "$target" = "$deployed" ] && exit 0
  [ "$target" = "$(cat "$STATE/failed" 2>/dev/null)" ] && exit 0

  case "$(ci_state "$target" || echo pending)" in
    pending)
      if [ "$target" != "$(cat "$STATE/waiting" 2>/dev/null)" ]; then
        log "${target:0:7} is on main; waiting for its CI"
        echo "$target" > "$STATE/waiting"
      fi
      exit 0
      ;;
    failure)
      log "CI failed on ${target:0:7}; not deploying it"
      echo "$target" > "$STATE/failed"
      exit 0
      ;;
  esac

  echo "$target" > "$STATE/failed" # cleared below once the deploy succeeds
  trap 'log "DEPLOY FAILED for ${target:0:7}; the previous containers keep running if the build failed. Will try the next commit on main."' ERR
  set -eE -o pipefail
  deploy "$target"
  set +eE +o pipefail
  trap - ERR
  echo "$target" > "$STATE/deployed"
  rm -f "$STATE/failed" "$STATE/waiting"
  log "deployed ${target:0:7}"
}

install() {
  [ "$(id -u)" -eq 0 ] || { echo "run with sudo"; exit 1; }
  mkdir -p "$STATE"
  # Everything up to the current commit is already deployed and migrated by hand.
  if [ ! -f "$STATE/deployed" ]; then git_ rev-parse HEAD > "$STATE/deployed"; fi
  if [ ! -f "$STATE/applied-migrations" ]; then
    ls -1 "$REPO"/server/migrations/*.sql | xargs -n1 basename > "$STATE/applied-migrations"
  fi
  cat > /etc/systemd/system/$UNIT.service << EOF
[Unit]
Description=Deploy SkinSense from origin/main when it changes and its CI passed
After=docker.service network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/bin/bash $REPO/deploy/autodeploy.sh run
StandardOutput=append:$LOG
StandardError=append:$LOG
TimeoutStartSec=90min
EOF
  cat > /etc/systemd/system/$UNIT.timer << EOF
[Unit]
Description=Check for a new SkinSense commit on main every 5 minutes

[Timer]
OnBootSec=3min
OnUnitInactiveSec=5min

[Install]
WantedBy=timers.target
EOF
  systemctl daemon-reload
  systemctl enable --now $UNIT.timer
  log "installed; deployed commit $(cut -c1-7 "$STATE/deployed"), $(wc -l < "$STATE/applied-migrations") migrations recorded"
}

status() {
  echo "deployed: $(git_ log --oneline -1 "$(cat "$STATE/deployed" 2>/dev/null || echo HEAD)")"
  [ -f "$STATE/failed" ] && echo "failed:   $(git_ log --oneline -1 "$(cat "$STATE/failed")" 2>/dev/null)"
  systemctl list-timers $UNIT.timer --no-pager | head -2
  tail -n 15 "$LOG" 2>/dev/null
}

main() {
  case "${1:-run}" in
    run) run ;;
    install) install ;;
    status) status ;;
    *) echo "usage: $0 [run|install|status]"; exit 2 ;;
  esac
}

main "$@"; exit $?
