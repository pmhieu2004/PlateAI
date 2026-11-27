#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
if [ ! -f .env ]; then
  command -v openssl >/dev/null 2>&1 || { echo 'Install openssl first.'; exit 1; }
  umask 077
  admin_password=$(openssl rand -hex 16)
  app_secret=$(openssl rand -hex 32)
  database_password=$(openssl rand -hex 24)
  printf 'APP_PORT=8000\nADMIN_USERNAME=admin\nADMIN_PASSWORD=%s\nAPP_SECRET=%s\nPOSTGRES_PASSWORD=%s\n' "$admin_password" "$app_secret" "$database_password" > .env
  printf 'Created local configuration in .env. Keep it private.\nUsername: admin\nPassword: %s\n' "$admin_password"
else
  echo 'Using existing .env. Your login details are stored in that file.'
fi
docker info >/dev/null
docker compose up -d --build --wait --wait-timeout 180
port_value=$(sed -n 's/^APP_PORT=//p' .env | head -n 1)
printf 'PlateAI is ready: http://localhost:%s\nStop: docker compose stop\n' "${port_value:-8000}"
