#!/bin/bash
# Smart Traffic Enforcement - Quick Start Script

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$PROJECT_DIR/smart_traffic_enforcement/venv"

echo "======================================"
echo "Smart Traffic Enforcement System"
echo "======================================"

# Check if venv exists
if [ ! -f "$VENV_DIR/bin/activate" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# Check if requirements are installed
if ! python -c "import ultralytics" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install --upgrade pip
    pip install -r "$PROJECT_DIR/smart_traffic_enforcement/requirements.txt"
fi

# Create necessary directories
mkdir -p "$PROJECT_DIR/smart_traffic_enforcement/data/db"
mkdir -p "$PROJECT_DIR/smart_traffic_enforcement/data/violations_img"
mkdir -p "$PROJECT_DIR/smart_traffic_enforcement/models"
mkdir -p "$PROJECT_DIR/smart_traffic_enforcement/reports"

# Validate settings
echo "Validating configuration..."
cd "$PROJECT_DIR/smart_traffic_enforcement"
python -m config.settings --validate

echo ""
echo "Starting Streamlit dashboard..."
echo "Open http://localhost:8501 in your browser"
echo "Press Ctrl+C to stop"
echo ""

# Run Streamlit
streamlit run smart_traffic_enforcement/app.py --server.port 8501 --server.headless true
