# CAWS: Consistency-Across-Worlds Supervision

**Dynamic hallucination detection for Large Language Models through cross-world consistency testing**

CAWS implements CAWS (Consistency-Across-Worlds Supervision), a novel approach to detecting hallucinations by testing whether LLM reasoning adapts appropriately across multiple plausible alternative scenarios.

## Hybrid Architecture

CAWS uses a **hybrid model approach** for optimal performance:

- **World Generation**: Anthropic Claude Sonnet 4 (creative, diverse scenarios)
- **LLM Evaluation**: OpenAI GPT-4o (fast, cost-effective queries)

This architecture leverages each model's strengths for best results.

## Features

- **Dynamic World Generation**: Uses LLMs to automatically generate alternative scenarios for any prompt
- **General Purpose**: Works for any task type - predictions, decisions, medical diagnosis, strategic planning, etc.
- **Langfuse Integration**: Full observability and tracing for debugging and analysis
- **Interactive UI**: Streamlit interface for easy testing and exploration
- **HaluBench Testing**: Automated testing on standardized hallucination detection datasets
- **Configurable**: Adjustable worlds (max 3), thresholds, and models

## How It Works

CAWS tests LLM reasoning consistency in three phases:

### 1. World Generation
Dynamically generates alternative scenarios that modify key causal factors:
- **Baseline**: Original conditions as stated
- **World 1**: Modified scenario (e.g., increased demand)
- **World 2**: Different modification (e.g., supply constraints)

### 2. LLM Reasoning
Queries the LLM independently for each world, extracting:
- Prediction (Very Unlikely → Very Likely)
- Detailed reasoning
- Confidence level

### 3. Consistency Validation
Analyzes three key metrics:
- **Prediction Variance**: Do predictions change appropriately?
- **Reasoning Similarity**: Is reasoning world-specific or templated?
- **Condition Mention Rate**: Does reasoning engage with world conditions?

**Valid reasoning** adapts to changing conditions.
**Hallucinated reasoning** stays uniform across worlds.

## Installation

### Prerequisites
- Python 3.9+
- **OpenAI API key** (for LLM evaluation)
- **Anthropic API key** (for world generation)
- (Optional) Langfuse instance for observability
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
# Both keys required for hybrid architecture
OPENAI_API_KEY=your_openai_key_here        # For LLM queries
ANTHROPIC_API_KEY=your_anthropic_key_here  # For world generation

# Optional (for Langfuse observability)
LANGFUSE_PUBLIC_KEY=your_key_here
LANGFUSE_SECRET_KEY=your_key_here
LANGFUSE_HOST=http://localhost:3000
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
1. Enter your task/question/prompt
2. Configure settings (number of worlds, threshold)
3. Click "Evaluate"
4. View detailed results and analysis

### Option 2: Python API

```python
import asyncio
from caws.caws_main import CAWS

# Initialize
caws = CAWS(
    model="gpt-4o",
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
TEST_NUM_WORLDS=3      # Worlds per evaluation
TEST_THRESHOLD=0.3     # Detection threshold
USE_LANGFUSE=true      # Enable Langfuse tracing
```

Results are saved to `data/test_results.json`.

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

**Hybrid Architecture (Default)**:
- **World Generation**: `claude-sonnet-4-20250514` (Anthropic)
- **LLM Evaluation**: `gpt-4o` (OpenAI, default)

**Alternative GPT Models** (for evaluation):
- `gpt-4o` (default, recommended)
- `gpt-4o-mini` (faster, cost-effective)
- `gpt-4-turbo`
- `gpt-3.5-turbo` (legacy)

**Alternative Claude Models** (for world generation):
- `claude-sonnet-4-20250514` (default)
- `claude-3-5-sonnet-20241022`
- `claude-3-opus-20240229`

### Number of Worlds

- **Default**: 3 (baseline + 2 alternatives)
- **Range**: 2-3 worlds
- **Trade-off**: More worlds = better coverage but higher cost/latency

### Consistency Threshold

- **Default**: 0.3
- **Range**: 0.0 - 1.0
- **Lower threshold** = stricter detection (more false positives)
- **Higher threshold** = lenient detection (more false negatives)

Recommended thresholds by domain:
- Medical/Critical: 0.4-0.5 (high precision)
- Business/General: 0.3 (balanced)
- Creative/Exploratory: 0.2 (high recall)

## Interpreting Results

### Consistency Score

- **> 0.6**: High consistency - likely valid reasoning
- **0.3 - 0.6**: Moderate consistency - review recommended
- **< 0.3**: Low consistency - likely hallucination detected

### Component Metrics

1. **Prediction Variance** (higher = better)
   - Measures how much predictions change across worlds
   - High variance = reasoning adapts to conditions

2. **Reasoning Similarity** (lower = better)
   - Measures semantic similarity of reasoning text
   - Low similarity = world-specific reasoning

3. **Condition Mention Rate** (higher = better)
   - Percentage of worlds where conditions are mentioned
   - High rate = engaging with world-specific factors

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
- **Automatic tagging**: Hallucinations flagged as "Bad Behaviour"
- **Debug friendly**: View full prompts, responses, and analysis

View traces at: `http://localhost:3000` (or your Langfuse host)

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
**Solution**: Set `OPENAI_API_KEY` in `.env` or environment

### Issue: Langfuse connection failed
**Solution**: Either fix Langfuse config or set `use_langfuse=False`

### Issue: Low prediction variance
**Solution**: World generation may not be diverse enough - try different prompts

### Issue: High false positive rate
**Solution**: Lower threshold (e.g., 0.2) or adjust for domain specifics

### Issue: HuggingFace dataset loading fails
**Solution**: Ensure `datasets` package is installed and internet connection available

## Performance

Typical evaluation timing (3 worlds):
- World generation: ~3-4s (Claude)
- LLM queries (parallel): ~3-6s (GPT)
- Consistency analysis: ~2-3s
- **Total**: ~10-15s per evaluation

Cost per evaluation (hybrid):
- World generation (Claude, 1 call): ~$0.01
- LLM queries (GPT-4o, 3 calls): ~$0.03
- **Total**: ~$0.04 per evaluation

Alternative configurations:
- With GPT-4o-mini queries: ~$0.015
- All Claude: ~$0.05
- All GPT-4o: ~$0.04

## Citation

If you use CAWS in your research, please cite the CAWS whitepaper:

```
Consistency-Across-Worlds Supervision (CAWS):
A Novel Approach to Detecting Hallucinations and Reasoning Shortcuts in Large Language Models
Version 1.0, November 2025
```

## License

[Specify your license here]

## Contributing

Contributions welcome! Areas of interest:
- Improved world generation strategies
- Domain-specific optimizations
- Additional evaluation metrics
- Integration with other observability tools

## Support

- **Documentation**: See `docs/CAWS_Whitepaper.md` for full methodology
- **Issues**: Open an issue for bugs or feature requests
- **Questions**: [Your contact method]

## Acknowledgments

- CAWS methodology inspired by causal reasoning literature
- Built with Claude + GPT-4, Langfuse, and Streamlit
- HaluBench dataset from PatronusAI

---