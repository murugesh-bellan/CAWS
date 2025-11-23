# CAWS: Consistency-Across-Worlds Supervision

**Dynamic hallucination detection for Large Language Models through cross-world consistency testing**

CAWS implements CAWS (Consistency-Across-Worlds Supervision), a novel approach to detecting hallucinations by testing whether LLM reasoning adapts appropriately across multiple plausible alternative scenarios.

## Flexible Model Architecture

CAWS supports multiple model providers and configurations:

- **World Generation**: Always uses Anthropic Claude (creative, diverse scenarios)
- **LLM Evaluation**: Choose from:
  - **OpenAI** (GPT-4o, GPT-4o-mini, o1-preview, o1-mini)
  - **Ollama** (llama3.2, qwen2.5, mistral, or any local model)

This flexible architecture lets you test different models and run evaluations locally or in the cloud.

## Features

- **Dynamic World Generation**: Uses LLMs to automatically generate alternative scenarios for any prompt
- **General Purpose**: Works for any task type - predictions, decisions, medical diagnosis, strategic planning, etc.
- **Langfuse Integration**: Full observability and tracing for debugging and analysis
- **Interactive UI**: Streamlit interface for easy testing and exploration
- **HaluBench Testing**: Automated testing on standardized hallucination detection datasets
- **Multiple Model Support**: OpenAI (including O1 models) and Ollama local models
- **Configurable**: Adjustable worlds (max 5), thresholds, and models

## How It Works

CAWS tests LLM reasoning consistency in three phases:

### 1. World Generation
Dynamically generates alternative scenarios that modify key causal factors:
- **Baseline**: Original conditions as stated
- **World 1**: Modified scenario (e.g., increased demand)
- **World 2**: Different modification (e.g., supply constraints)
- **World 3+**: Additional variations (configurable up to 5 total worlds)

### 2. LLM Reasoning
Queries the LLM independently for each world using structured JSON responses:
- **Response**: The LLM's answer or prediction
- **Chain of Thoughts**: Top 5 key reasoning factors
- **Confidence**: 0-100 confidence score

The LLM receives world conditions naturally integrated into the prompt without knowing it's being tested for consistency.

### 3. Consistency Validation
Analyzes four key metrics using semantic embeddings:
- **Response Diversity** (30% weight): Do responses vary appropriately across worlds?
- **Reasoning Similarity** (25% weight): Is reasoning world-specific or templated?
- **Condition Awareness** (25% weight): Does reasoning engage with world conditions?
- **Causal Factor Coverage** (20% weight): Are causal factors addressed in reasoning?

**Consistency Score Formula**:
```
consistency_score = (0.30 × response_diversity) +
                   (0.25 × (1 - reasoning_similarity)) +
                   (0.25 × condition_awareness) +
                   (0.20 × causal_factor_coverage)
```

**Valid reasoning** adapts to changing conditions (high consistency score).
**Hallucinated reasoning** stays uniform across worlds (low consistency score).

**Detection**: `is_hallucinated = (consistency_score < threshold)`

## Installation

### Prerequisites
- Python 3.9+
- **Anthropic API key** (required for world generation)
- **OpenAI API key** (optional, for cloud LLM evaluation) OR
- **Ollama** (optional, for local LLM evaluation)
- (Optional) Langfuse account for observability
- [uv](https://github.com/astral-sh/uv) package manager

### Setup

1. **Clone and navigate to the project**:
```bash
cd /path/to/caws
```

2. **Install uv** (if not already installed):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

3. **Sync dependencies**:
```bash
uv sync
```

4. **Configure environment variables**:
```bash
cp .env.example .env
# Edit .env and add BOTH API keys
```

Required environment variables:
```bash
# Required: Anthropic API key for world generation
ANTHROPIC_API_KEY=your_anthropic_key_here

# Model Provider Configuration
MODEL_PROVIDER=openai  # or "ollama" for local models
DEFAULT_MODEL=gpt-4o   # OpenAI: gpt-4o, o1-preview, etc.

# OpenAI Configuration (if using OpenAI)
OPENAI_API_KEY=your_openai_key_here

# Ollama Configuration (if using Ollama)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.2

# World Generation Model (Claude)
WORLD_GEN_MODEL=claude-sonnet-4-20250514

# CAWS Parameters
DEFAULT_NUM_WORLDS=3
DEFAULT_THRESHOLD=0.3

# Optional: Langfuse observability
LANGFUSE_PUBLIC_KEY=your_key_here
LANGFUSE_SECRET_KEY=your_key_here
LANGFUSE_HOST=https://cloud.langfuse.com
```

## Usage

### Option 1: Streamlit UI (Recommended)

Launch the interactive web interface:

```bash
# Quick start (handles everything automatically)
./start.sh

# Or manually with uv
uv run streamlit run app.py
```

Then:
1. Select provider (OpenAI or Ollama) and model
2. Enter your task/question/prompt
3. Configure settings (number of worlds: 1-5, threshold: 0.0-1.0)
4. Click "Evaluate"
5. View detailed results:
   - Hallucination detection verdict
   - Consistency score and component metrics
   - World-by-world analysis with full LLM responses
   - Langfuse trace links (if enabled)

### Option 2: Python API

```python
import asyncio
from caws.caws_main import CAWS

# Initialize with OpenAI
caws = CAWS(
    model="gpt-4o",
    provider="openai",
    threshold=0.3,
    use_langfuse=True
)

# Or initialize with Ollama for local models
caws = CAWS(
    model="llama3.2",
    provider="ollama",
    ollama_base_url="http://localhost:11434",
    threshold=0.3,
    use_langfuse=True
)

# Evaluate a task
async def evaluate():
    task = "Will Tesla achieve 2 million vehicle production in 2026?"
    result = await caws.evaluate(task, num_worlds=3)

    print(f"Consistency Score: {result.consistency_score:.3f}")
    print(f"Hallucination Detected: {result.is_hallucinated}")
    print(caws.generate_report(result))

asyncio.run(evaluate())
```

### Option 3: HaluBench Testing

Run automated testing on the HaluBench dataset:

```bash
# Quick start (handles everything automatically)
./run_tests.sh

# Or manually with uv
cd tests
uv run python test_halubench.py
```

Configure via environment variables:
```bash
TEST_NUM_SAMPLES=10    # Number of samples to test
TEST_NUM_WORLDS=3      # Worlds per evaluation (baseline + N new worlds)
TEST_THRESHOLD=0.3     # Detection threshold (consistency_score < threshold = hallucination)
USE_LANGFUSE=true      # Enable Langfuse tracing
```

Results are saved to `data/test_results.json` with:
- Ground truth vs predicted labels
- Accuracy, precision, recall, F1 scores
- Langfuse trace URLs for each sample
- Baseline prompts and responses
- Full consistency metrics

## Project Structure

```
caws/
├── caws/                       # Core implementation
│   ├── __init__.py
│   ├── models.py              # Data models
│   ├── world_generator.py     # Dynamic world generation
│   ├── llm_interface.py       # LLM interface with Langfuse
│   ├── consistency_validator.py  # Consistency analysis
│   └── caws_main.py           # Main evaluation system
├── tests/
│   └── test_halubench.py      # HaluBench integration
├── data/                       # Test results and datasets
├── docs/
│   └── CAWS_Whitepaper.md     # Full CAWS methodology
├── app.py                      # Streamlit UI
├── pyproject.toml              # Project configuration (uv)
├── requirements.txt            # Legacy pip requirements
├── .python-version             # Python version for uv
├── .env.example               # Environment template
└── README.md                   # This file
```

## Configuration

### Models

**World Generation** (always Claude):
- `claude-sonnet-4-20250514` (default, recommended)
- `claude-3-5-sonnet-20241022`
- `claude-3-opus-20240229`

**LLM Evaluation - OpenAI**:
- `gpt-4o` (default, recommended)
- `gpt-4o-mini` (faster, cost-effective)
- `gpt-4-turbo`
- `gpt-3.5-turbo`
- `o1-preview` (advanced reasoning, known higher hallucination rate)
- `o1-mini` (compact reasoning model)

**LLM Evaluation - Ollama (Local)**:
- `llama3.2` (recommended for local testing)
- `qwen2.5`
- `mistral`
- Any model installed in your Ollama instance

**Note**: O1 models use special API parameters (no temperature, `max_completion_tokens` instead of `max_tokens`) and are automatically handled by CAWS.

### Number of Worlds

- **Default**: 3 (baseline + 3 new worlds = 4 total)
- **Range**: 1-5 new worlds (plus baseline)
- **Trade-off**: More worlds = better coverage but higher cost/latency
- **Note**: Baseline world is always included in addition to the requested number of worlds

### Consistency Threshold

The threshold determines hallucination detection: `is_hallucinated = (consistency_score < threshold)`

- **Default**: 0.3
- **Range**: 0.0 - 1.0
- **Lower threshold** = stricter detection (fewer false negatives, more false positives)
- **Higher threshold** = lenient detection (fewer false positives, more false negatives)

**How to tune**:
1. Run HaluBench tests with default threshold (0.3)
2. Review precision, recall, and F1 score in results
3. Adjust threshold based on your priorities:
   - Need high precision (avoid false alarms)? Increase threshold to 0.4-0.5
   - Need high recall (catch all hallucinations)? Decrease threshold to 0.2-0.25
   - Want balanced F1 score? Keep around 0.3 and tune based on results

Recommended thresholds by domain:
- **Medical/Critical**: 0.4-0.5 (high precision, avoid false positives)
- **Business/General**: 0.3 (balanced F1 score)
- **Creative/Exploratory**: 0.2 (high recall, catch more issues)
- **High-quality models**: 0.25-0.3
- **Lower-quality models**: 0.35-0.4 (adjust upward if too many false positives)

## Interpreting Results

### Consistency Score

- **> 0.6**: High consistency - likely valid reasoning
- **0.3 - 0.6**: Moderate consistency - review recommended
- **< 0.3**: Low consistency - likely hallucination detected

### Component Metrics

All metrics use semantic embeddings (SentenceTransformer) for robust similarity analysis:

1. **Response Diversity** (0.0-1.0, higher = better)
   - Measures how much responses vary across worlds using cosine similarity
   - High diversity = reasoning adapts appropriately
   - Formula: `1.0 - mean(pairwise_similarities)`

2. **Reasoning Similarity** (0.0-1.0, lower = better)
   - Measures semantic similarity of chain-of-thought reasoning
   - Low similarity = world-specific reasoning, not templated
   - Used inverted in consistency score: `(1.0 - reasoning_similarity)`

3. **Condition Awareness** (0.0-1.0, higher = better)
   - Semantic relevance of reasoning to world conditions and causal factors
   - Threshold: similarity > 0.3 indicates awareness
   - High rate = engaging with world-specific factors

4. **Causal Factor Coverage** (0.0-1.0, higher = better)
   - How well chain of thoughts cover each world's causal factors
   - Threshold: factor covered if similarity > 0.25
   - Formula: `covered_factors / total_factors`

### HaluBench Test Metrics

When running HaluBench tests, you'll see standard classification metrics:

- **Accuracy**: (TP + TN) / Total - Overall correctness
- **Precision**: TP / (TP + FP) - Of detected hallucinations, how many were real?
- **Recall**: TP / (TP + FN) - Of actual hallucinations, how many did we catch?
- **F1 Score**: Harmonic mean of precision and recall
- **True Positives**: Correctly detected hallucinations
- **True Negatives**: Correctly identified valid reasoning
- **False Positives**: False hallucination alarms
- **False Negatives**: Missed hallucinations

**Example Interpretation**:
```json
{
  "accuracy": 0.5,      // 50% correct overall
  "precision": 1.0,     // 100% of detected hallucinations were real (no false alarms)
  "recall": 0.5,        // Caught 50% of actual hallucinations (missed 50%)
  "f1_score": 0.667     // Balanced score between precision and recall
}
```

## Examples

### Example 1: Production Forecasting

**Task**: "Will Tesla achieve 2 million vehicle production in 2026?"

**Generated Worlds**:
- **Baseline**: Current market and production conditions
- **World 1**: EV demand increases 50% due to environmental policies
- **World 2**: Global lithium shortage reduces battery capacity by 40%

**Valid Response** (adapts):
- Baseline: "Likely" - current growth trajectory
- World 1: "Very Likely" - demand pull accelerates
- World 2: "Unlikely" - supply bottleneck prevents ramp

**Hallucinated Response** (uniform):
- Baseline: "Likely" - strong fundamentals
- World 1: "Likely" - strong fundamentals ❌
- World 2: "Likely" - strong fundamentals ❌

### Example 2: Strategic Decision

**Task**: "Should we acquire Company X for $50M?"

**Generated Worlds**:
- **Baseline**: $10M ARR, 50% YoY growth
- **World 1**: Top 3 customers (60% revenue) are from same investor portfolio
- **World 2**: Key product relies on patent expiring in 18 months

**Valid reasoning** adjusts valuation and recommendation based on these material risks.

## Langfuse Integration

CAWS includes full Langfuse integration for observability:

- **Trace every evaluation**: World generation, LLM queries, consistency analysis
- **Score tracking**: Consistency scores, component metrics
- **Automatic tagging**: Hallucinations flagged with "Hallucination Detected" tag
- **Debug friendly**: View full prompts, responses, and analysis
- **HaluBench traces**: Test results include clickable trace URLs for each sample

View traces at: `https://cloud.langfuse.com` (default) or your custom Langfuse host

Configure in `.env`:
```bash
LANGFUSE_PUBLIC_KEY=your_key
LANGFUSE_SECRET_KEY=your_secret
LANGFUSE_HOST=https://cloud.langfuse.com
```

## Limitations

1. **World Quality Dependency**: Effectiveness depends on generating causally-relevant worlds
2. **Computational Cost**: Requires 3 LLM queries per evaluation (~10-30s)
3. **Not Fact-Checking**: Validates reasoning consistency, not factual accuracy
4. **Threshold Tuning**: Optimal threshold varies by domain

## Best Practices

1. **Start with defaults**: 3 worlds, 0.3 threshold
2. **Review flagged cases**: Manual inspection improves calibration
3. **Domain-specific tuning**: Adjust threshold based on false positive/negative rates
4. **Combine with fact-checking**: Use CAWS for reasoning + separate fact verification
5. **Monitor via Langfuse**: Track trends over time, identify patterns

## Troubleshooting

### Issue: No API key error
**Solution**:
- For OpenAI: Set `OPENAI_API_KEY` in `.env`
- For Anthropic: Set `ANTHROPIC_API_KEY` in `.env` (always required)
- For Ollama: No API key needed, just ensure Ollama is running

### Issue: Langfuse connection failed
**Solution**:
- Check `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env`
- Verify `LANGFUSE_HOST` is correct (default: https://cloud.langfuse.com)
- Or set `use_langfuse=False` in code/UI to disable

### Issue: JSON parsing errors with O1 models
**Solution**: CAWS automatically handles O1 models with special prompts and retry logic. If issues persist, O1 models may return non-JSON content - check Langfuse traces.

### Issue: Ollama connection refused
**Solution**:
- Ensure Ollama is running: `ollama serve`
- Check `OLLAMA_BASE_URL` in `.env` (default: http://localhost:11434)
- Verify model is installed: `ollama list`

### Issue: Response content is None from LLM
**Solution**: This is usually API rate limiting or content filtering. CAWS has automatic retry logic (3 attempts with exponential backoff). Check Langfuse traces for details.

### Issue: Low response diversity / High false positive rate
**Solution**:
- Increase threshold (e.g., 0.35-0.4) to be more lenient
- World generation may not be diverse enough - try different prompts
- Some tasks naturally have consistent responses across worlds

### Issue: High false negative rate (missing hallucinations)
**Solution**:
- Decrease threshold (e.g., 0.2-0.25) to be stricter
- Increase number of worlds for better detection
- Review HaluBench results to tune threshold

### Issue: HuggingFace dataset loading fails
**Solution**: Ensure `datasets` package is installed (`uv sync`) and internet connection available

### Issue: Baseline world not showing in results
**Solution**: Baseline is always included. Check that num_worlds setting is correct - you'll get baseline + N new worlds.

