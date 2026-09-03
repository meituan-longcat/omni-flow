#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash omni_flow/ci/setup_worker_ssh.sh <worker-host-or-ip> [remote-user]

Run this once on the CI head. It creates the CI SSH key when absent, asks you
to verify a previously unknown worker host key, installs the public key on the
worker, and validates strict noninteractive login.

Environment overrides:
  OMNI_CI_PD_SSH_IDENTITY    private key (default: ~/.ssh/omni_flow_ci_ed25519)
  OMNI_CI_PD_KNOWN_HOSTS     known-hosts file (default: ~/.ssh/omni_flow_ci_known_hosts)
  OMNI_CI_PD_REMOTE_USER     remote user when [remote-user] is omitted
  OMNI_CI_SSH_ACCEPT_HOST_KEY=1  accept a new displayed host key noninteractively
EOF
}

die() {
  echo "[worker-ssh-setup] ERROR: $*" >&2
  exit 2
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  usage
  exit 0
fi
[[ $# -ge 1 && $# -le 2 ]] || { usage >&2; exit 2; }

worker_host=$1
[[ $worker_host =~ ^[A-Za-z0-9._-]+$ ]] \
  || die "worker host contains unsupported characters: $worker_host"
remote_user=${2:-${OMNI_CI_PD_REMOTE_USER:-$(id -un)}}
[[ $remote_user =~ ^[A-Za-z0-9._-]+$ ]] \
  || die "remote user contains unsupported characters: $remote_user"

identity=${OMNI_CI_PD_SSH_IDENTITY:-$HOME/.ssh/omni_flow_ci_ed25519}
known_hosts=${OMNI_CI_PD_KNOWN_HOSTS:-$HOME/.ssh/omni_flow_ci_known_hosts}
public_key=$identity.pub

for command_name in ssh ssh-keygen ssh-keyscan ssh-copy-id; do
  command -v "$command_name" >/dev/null \
    || die "required command is unavailable: $command_name"
done

mkdir -p -- "$(dirname -- "$identity")" "$(dirname -- "$known_hosts")"
chmod 700 -- "$(dirname -- "$identity")"

if [[ ! -e $identity ]]; then
  echo "[worker-ssh-setup] creating key: $identity"
  ssh-keygen -t ed25519 -a 100 -N '' -C "omni-flow-ci@$(hostname)" -f "$identity"
elif [[ ! -f $identity ]]; then
  die "identity exists but is not a regular file: $identity"
fi
chmod 600 -- "$identity"

if [[ ! -e $public_key ]]; then
  ssh-keygen -y -f "$identity" >"$public_key"
fi
chmod 644 -- "$public_key"
touch -- "$known_hosts"
chmod 600 -- "$known_hosts"

scan_file=$(mktemp)
cleanup() { rm -f -- "$scan_file"; }
trap cleanup EXIT
ssh-keyscan -T 10 "$worker_host" >"$scan_file" 2>/dev/null \
  || die "could not scan an SSH host key from $worker_host"
[[ -s $scan_file ]] || die "worker returned no SSH host key: $worker_host"

if ssh-keygen -F "$worker_host" -f "$known_hosts" >/dev/null; then
  existing_keys=$(mktemp)
  trap 'rm -f -- "$scan_file" "$existing_keys"' EXIT
  ssh-keygen -F "$worker_host" -f "$known_hosts" | awk '!/^#/ {print $2, $3}' >"$existing_keys"
  if ! awk 'NR==FNR { known[$1 SUBSEP $2]=1; next }
            known[$2 SUBSEP $3] { matched=1 }
            END { exit matched ? 0 : 1 }' "$existing_keys" "$scan_file"; then
    die "worker host key changed; inspect $known_hosts before continuing"
  fi
else
  echo "[worker-ssh-setup] new host key fingerprint(s):"
  ssh-keygen -lf "$scan_file"
  if [[ ${OMNI_CI_SSH_ACCEPT_HOST_KEY:-0} != 1 ]]; then
    [[ -t 0 ]] || die "confirmation requires a terminal; verify the fingerprint and rerun with OMNI_CI_SSH_ACCEPT_HOST_KEY=1"
    read -r -p "Trust this worker host key? [y/N] " answer
    [[ $answer == y || $answer == Y ]] || die "host key was not accepted"
  fi
  cat "$scan_file" >>"$known_hosts"
fi

echo "[worker-ssh-setup] installing public key on $remote_user@$worker_host"
echo "[worker-ssh-setup] enter the worker password if prompted"
ssh-copy-id \
  -i "$public_key" \
  -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes \
  -o "UserKnownHostsFile=$known_hosts" \
  "$remote_user@$worker_host"

echo "[worker-ssh-setup] validating passwordless login"
ssh \
  -i "$identity" \
  -o BatchMode=yes \
  -o IdentitiesOnly=yes \
  -o StrictHostKeyChecking=yes \
  -o "UserKnownHostsFile=$known_hosts" \
  "$remote_user@$worker_host" \
  'printf "hostname=%s user=%s\n" "$(hostname)" "$(id -un)"'

echo "[worker-ssh-setup] ready: $remote_user@$worker_host"
