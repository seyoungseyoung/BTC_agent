#!/bin/bash

echo "Starting BTC Agent Trading System..."
echo ""

# Check Python installation
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

# Check Redis
echo "Checking Redis connection..."
if ! redis-cli ping &> /dev/null; then
    echo "Warning: Redis server not responding. Please start Redis first."
    echo "Run: redis-server"
    exit 1
fi

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    echo "Activating virtual environment..."
    source .venv/bin/activate
elif [ -d "venv" ]; then
    source venv/bin/activate
fi

# Install dependencies if needed
echo "Checking dependencies..."
if ! python -c "import redis" &> /dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Run the trading system
echo ""
echo "Starting BTC Agent in daemon mode..."
echo "Press Ctrl+C to stop"
echo ""

python run_daemon.py --mode daemon