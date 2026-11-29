#!/usr/bin/env bash
# Start the demo in GitHub Codespaces:  bash deploy/codespace.sh [--public] [--rebuild]
#   --public   no sign-in: anyone with the link can use, upload and delete (demo database only)
#   --rebuild  use after code changes
set -euo pipefail
cd "$(dirname "$0")/.."

public=false rebuild=false
for a in "$@"; do
  case "$a" in
    --public) public=true ;;
    --rebuild) rebuild=true ;;
    *) echo "Unknown option: $a"; exit 1 ;;
  esac
done
needed=(MONGODB_URI QDRANT_URL QDRANT_API_KEY GROQ_API_KEY)
if $public; then require=false; else require=true; needed+=(APP_PASSWORD); fi

missing=()
for k in "${needed[@]}"; do
  [ -n "${!k:-}" ] || missing+=("$k")
done
if [ ${#missing[@]} -gt 0 ]; then
  echo "Missing Codespaces secrets: ${missing[*]}"
  echo "Add them in GitHub > Settings > Codespaces > Secrets (with access to this repo), then reload this Codespace."
  exit 1
fi
if ! $public && [ ${#APP_PASSWORD} -lt 12 ]; then echo "APP_PASSWORD must have at least 12 characters."; exit 1; fi

# a separate database and collection, so visitors never see your own documents
export MONGODB_DB="${DEMO_MONGODB_DB:-citelens_demo}" QDRANT_COLLECTION="${DEMO_QDRANT_COLLECTION:-citelens_demo}"

echo "1/3  MongoDB Atlas must allow this address: $(curl -s --max-time 10 https://checkip.amazonaws.com || echo unknown)"
if $rebuild || ! docker image inspect citelens >/dev/null 2>&1; then
  echo "2/3  Building the app (5-15 minutes the first time)"
  # the machine's own network is more reliable here than Docker's; failed downloads resume from the last finished step
  built=false
  for attempt in 1 2 3; do
    if docker build --network=host -t citelens .; then built=true; break; fi
    echo "Build attempt $attempt failed."
    if [ "$attempt" -lt 3 ]; then echo "Trying again in 20 seconds."; sleep 20; fi
  done
  if ! $built; then
    echo "The build failed 3 times. Connection check:"
    curl -s -o /dev/null --max-time 20 -w "  pypi.org: %{http_code} in %{time_total}s
" https://pypi.org/simple/filelock/ || true
    curl -s -o /dev/null --max-time 20 -w "  files.pythonhosted.org: %{http_code} in %{time_total}s
" https://files.pythonhosted.org/ || true
    exit 1
  fi
else
  echo "2/3  Using the existing build"
fi
echo "3/3  Starting"
docker rm -f citelens >/dev/null 2>&1 || true
docker run -d --name citelens -p 8000:8080 -e REQUIRE_PASSWORD=$require -e APP_PASSWORD -e MONGODB_URI -e MONGODB_DB \
  -e QDRANT_URL -e QDRANT_API_KEY -e QDRANT_COLLECTION -e GROQ_API_KEY citelens >/dev/null
for _ in $(seq 1 90); do
  if curl -sf --max-time 3 http://localhost:8000/livez >/dev/null; then
    echo
    if [ -n "${CODESPACE_NAME:-}" ]; then
      echo "Running: https://${CODESPACE_NAME}-8000.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}"
      $public && echo "No sign-in: anyone with the link can use it, upload and delete."
      echo "To share it: Ports tab > right-click 8000 > Port Visibility > Public"
    else
      echo "Running: http://localhost:8000"
    fi
    echo "Logs: docker logs -f citelens      Stop: docker rm -f citelens"
    exit 0
  fi
  sleep 1
done
echo "The app did not start. Last log lines:"
docker logs --tail 30 citelens
exit 1
