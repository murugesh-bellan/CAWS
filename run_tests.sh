#!/bin/bash

# Test script for CAWS with HaluBench

echo "🧪 CAWS: HaluBench Testing"
echo "================================"
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "⚠️  No .env file found. Please create one from .env.example"
    exit 1
fi

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "⚠️  uv is not installed"
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.cargo/bin:$PATH"
fi

# Sync dependencies
echo "📦 Syncing dependencies with uv..."
uv sync
echo "✅ Dependencies ready"
echo ""

# Configuration
NUM_SAMPLES=${1:-10}
NUM_WORLDS=${2:-3}
THRESHOLD=${3:-0.3}

echo "Configuration:"
echo "  Samples: $NUM_SAMPLES"
echo "  Worlds: $NUM_WORLDS"
echo "  Threshold: $THRESHOLD"
echo ""

# Set environment variables
export TEST_NUM_SAMPLES=$NUM_SAMPLES
export TEST_NUM_WORLDS=$NUM_WORLDS
export TEST_THRESHOLD=$THRESHOLD

# Run tests
echo "🚀 Running tests..."
echo ""
cd tests
uv run python test_halubench.py

# Check results
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ Tests completed successfully"
    echo "📊 Results saved to data/test_results.json"
else
    echo ""
    echo "❌ Tests failed"
    exit 1
fi
