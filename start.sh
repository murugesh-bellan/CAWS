#!/bin/bash

# Quick start script for CAWS

echo "🔍 CAWS: Consistency-Across-Worlds Supervision"
echo "=================================================="
echo ""

# Check if .env exists
if [ ! -f .env ]; then
    echo "⚠️  No .env file found. Creating from template..."
    cp .env.example .env
    echo "✅ Created .env file. Please edit it and add your API keys."
    echo ""
    exit 1
fi

# Check if OPENAI_API_KEY is set
if ! grep -q "OPENAI_API_KEY=.*[a-zA-Z0-9]" .env; then
    echo "⚠️  OPENAI_API_KEY not set in .env file"
    echo "Please edit .env and add your OpenAI API key"
    echo ""
    exit 1
fi

# Check if ANTHROPIC_API_KEY is set
if ! grep -q "ANTHROPIC_API_KEY=.*[a-zA-Z0-9]" .env; then
    echo "⚠️  ANTHROPIC_API_KEY not set in .env file"
    echo "Please edit .env and add your Anthropic API key"
    echo ""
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
echo "✅ Dependencies synced"
echo ""

# Start Streamlit app
echo "🚀 Launching CAWS UI..."
echo "Opening http://localhost:8501"
echo ""
uv run streamlit run app.py
