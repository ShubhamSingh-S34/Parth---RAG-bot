#!/bin/bash
# ─────────────────────────────────────────────────────────────
#  DharmaBot — Start Script
#  Run this from the dharmabot/ root folder:  bash start.sh
# ─────────────────────────────────────────────────────────────

set -e

echo ""
echo "  ┌──────────────────────────────────────┐"
echo "  │       🕉️  DharmaBot is starting       │"
echo "  └──────────────────────────────────────┘"
echo ""

# Check .env exists
if [ ! -f ".env" ]; then
  if [ -f ".env.example" ]; then
    echo "  ⚠️  No .env file found."
    echo "      Copy .env.example to .env and add your ANTHROPIC_API_KEY."
    echo ""
    echo "      Run:  cp .env.example .env"
    echo "      Then: open .env and paste your key from https://console.anthropic.com"
    echo ""
    exit 1
  fi
fi

# Check Python
if ! command -v python3 &> /dev/null; then
  echo "  ❌ Python 3 not found. Please install Python 3.9+"
  exit 1
fi

# Install dependencies if needed
echo "  📦 Checking dependencies..."
pip3 install -r backend/requirements.txt -q

echo ""
echo "  🚀 Starting server on http://localhost:8000"
echo "  📖 Open your browser to http://localhost:8000"
echo ""
echo "  Press Ctrl+C to stop."
echo ""

# Start the server from the backend folder
cd backend && python3 -m uvicorn server:app --host 0.0.0.0 --port 8000 --reload
