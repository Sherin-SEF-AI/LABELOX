#!/bin/bash
# LABELOX setup script

set -e

echo "Setting up LABELOX..."

# Check Python 3.11+
PYTHON_VERSION=$(python3 --version 2>&1 | grep -oP '\d+\.\d+')
MAJOR=$(echo "$PYTHON_VERSION" | cut -d. -f1)
MINOR=$(echo "$PYTHON_VERSION" | cut -d. -f2)

if [ "$MAJOR" -lt 3 ] || ([ "$MAJOR" -eq 3 ] && [ "$MINOR" -lt 11 ]); then
    echo "ERROR: Python 3.11+ required (found $MAJOR.$MINOR)"
    exit 1
fi
echo "Python $PYTHON_VERSION OK"

# Create virtualenv
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi
source .venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Download SAM model (vit_b — 375MB)
echo "Downloading SAM model..."
python3 -c "
from transformers import SamModel, SamProcessor
print('Downloading SAM model...')
SamModel.from_pretrained('facebook/sam-vit-base')
SamProcessor.from_pretrained('facebook/sam-vit-base')
print('SAM model ready.')
"

# Download CLIP model for scene classification
echo "Downloading CLIP model..."
python3 -c "
from transformers import CLIPModel, CLIPProcessor
print('Downloading CLIP model...')
CLIPModel.from_pretrained('openai/clip-vit-base-patch32')
CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
print('CLIP model ready.')
"

# Initialize database
echo "Initializing database..."
python3 -c "from core.database import init_db; init_db()"

# Create data directories
mkdir -p data/projects data/models

echo ""
echo "LABELOX setup complete."
echo "Run desktop app:   python3 desktop/main.py"
echo "Run web backend:   uvicorn web.backend.main:app --reload"
echo "Run web frontend:  cd web/frontend && npm run dev"
