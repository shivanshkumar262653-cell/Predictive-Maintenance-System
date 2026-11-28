#!/bin/bash
# One-shot setup, train, and run script
# Usage: bash scripts/run.sh
set -e
echo "====== Predictive Maintenance Intelligence System ======"
echo "Step 1: Installing Python dependencies..."
pip install -r requirements.txt -q

echo "Step 2: Training the ANN (synthetic data)..."
python scripts/train.py

echo "Step 3: Starting the FastAPI backend..."
echo "API will be available at http://localhost:8000"
echo "Swagger docs: http://localhost:8000/docs"
python scripts/run_server.py &
BACKEND_PID=$!

echo "Step 4: Starting the React frontend..."
cd frontend && npm install && npm run dev &
FRONTEND_PID=$!

echo ""
echo "System running:"
echo "  Backend:  http://localhost:8000"
echo "  Frontend: http://localhost:5173"
echo "  API Docs: http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop."
wait
