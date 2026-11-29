#!/bin/sh
# Free-hosting entrypoint: seed data + models + policy index, start the API in the background, serve the desk on 7860.
set -e
if { [ "$RESOLVE_SMALL_PROVIDER" = "groq" ] || [ "$RESOLVE_STRONG_PROVIDER" = "groq" ]; } && [ -z "$RESOLVE_GROQ_API_KEY" ]; then
  echo "ERROR: add RESOLVE_GROQ_API_KEY as a Space secret (free key: https://console.groq.com)" >&2
fi
python -m resolveai setup
python -m resolveai serve --host 127.0.0.1 --port 8000 &
for i in $(seq 1 60); do python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" 2>/dev/null && break; sleep 2; done
export GRADIO_SERVER_PORT="${PORT:-7860}"
exec python ui/gradio_app.py
