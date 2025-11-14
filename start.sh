#!/usr/bin/env bash
set -e

# =========================================================
# 🚀 Gemma-2 Chatbot Launcher (Ollama + Backend + UI)
# =========================================================

# --- Config ---
MODEL="gemma2:9b"
BACKEND_PORT=9091
UI_PORT=9062
OLLAMA_PORT=11434
LOG_DIR="./logs"

mkdir -p "$LOG_DIR"

# --- Helper: Kill ports if busy ---
kill_port() {
    local port="$1"
    if command -v lsof >/dev/null 2>&1; then
        local pids
        pids=$(lsof -ti tcp:"$port" || true)
        if [[ -n "$pids" ]]; then
            echo "⚠️  Killing existing process on port $port ($pids)"
            kill $pids >/dev/null 2>&1 || true
        fi
    else
        fuser -k "$port"/tcp >/dev/null 2>&1 || true
    fi
}

# --- 1️⃣ Activate virtual environment ---
if [[ -d ".venv" ]]; then
    source .venv/bin/activate
else
    echo "⚠️  No .venv found. Creating one..."
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -U pip
    pip install fastapi uvicorn streamlit pandas chromadb sentence-transformers requests
fi

# --- 2️⃣ Start Ollama service ---
echo "🔍 Checking Ollama status..."
if ! pgrep -x "ollama" >/dev/null; then
    echo "🚀 Starting Ollama daemon..."
    nohup ollama serve > "$LOG_DIR/ollama.log" 2>&1 &
    sleep 3
else
    echo "✅ Ollama already running."
fi

# --- 3️⃣ Ensure the Gemma model is available ---
if ! curl -s http://localhost:$OLLAMA_PORT/api/tags | grep -q "$MODEL"; then
    echo "⬇️  Pulling model $MODEL ..."
    ollama pull "$MODEL"
else
    echo "✅ Model $MODEL already available."
fi

# --- 4️⃣ Kill existing backend/UI ports ---
for port in $BACKEND_PORT $UI_PORT; do
    kill_port "$port"
done

# --- 5️⃣ Start backend ---
echo "⚙️  Starting FastAPI backend on port $BACKEND_PORT ..."
nohup uvicorn backend:app --host 0.0.0.0 --port $BACKEND_PORT --reload > "$LOG_DIR/backend.log" 2>&1 &
BACK_PID=$!
sleep 3

# --- 6️⃣ Start Streamlit UI ---
echo "💬 Starting Streamlit UI on port $UI_PORT ..."
nohup streamlit run ui.py --server.port $UI_PORT --server.address 0.0.0.0 > "$LOG_DIR/ui.log" 2>&1 &

# --- 7️⃣ Done ---
echo "✅ All components started successfully!"
echo "   • Ollama → port $OLLAMA_PORT"
echo "   • Backend → http://localhost:$BACKEND_PORT"
echo "   • UI → http://localhost:$UI_PORT"
echo "🪶 Logs: $LOG_DIR/{ollama.log,backend.log,ui.log}"

wait $BACK_PID
