"""
Streamlit UI for CAWS - Interactive Hallucination Detection
"""

import streamlit as st
import asyncio
import os
from dotenv import load_dotenv
from caws.caws_main import CAWS
from langfuse import get_client

load_dotenv()

# Initialize Langfuse
try:
    langfuse = get_client()
    langfuse_enabled = True
except Exception as e:
    st.warning(f"Langfuse initialization failed: {e}")
    langfuse_enabled = False

# Page config
st.set_page_config(
    page_title="CAWS - Hallucination Detection",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS for header only
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        margin-bottom: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# Title
st.markdown('<div class="main-header">🔍 CAWS: Consistency-Across-Worlds Supervision</div>', unsafe_allow_html=True)
st.markdown("**Dynamic hallucination detection through cross-world consistency testing**")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("Model Settings")

    # Provider selection
    provider = st.selectbox(
        "Provider",
        ["OpenAI", "Ollama"],
        index=0,
        help="Choose between OpenAI API or local Ollama models"
    )

    provider_key = provider.lower()

    # Model selection based on provider
    if provider == "OpenAI":
        model = st.selectbox(
            "Model",
            [
                "gpt-4o",
                "gpt-4o-mini",
                "gpt-4-turbo",
                "gpt-3.5-turbo",
                "o1-preview",
                "o1-mini"
            ],
            index=0,
            help="o1-preview and o1-mini are reasoning models with different hallucination patterns"
        )

        # Show warning for o1 models
        if model.startswith("o1"):
            st.warning("⚠️ **O1 Reasoning Models**: These models use extended reasoning and may show different hallucination patterns. Good for testing CAWS detection capabilities.")
    else:
        # Ollama models
        ollama_model = st.text_input(
            "Ollama Model",
            value=os.getenv("OLLAMA_MODEL", "llama3.2"),
            help="Enter the name of your Ollama model (e.g., llama3.2, qwen2.5, mistral)"
        )
        model = ollama_model

        ollama_url = st.text_input(
            "Ollama URL",
            value=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            help="Base URL for your Ollama server"
        )

        st.info("💡 **Ollama**: Using local models. Make sure Ollama is running with `ollama serve` and your model is pulled with `ollama pull {model}`")

    num_worlds = st.slider(
        "Number of Worlds",
        min_value=2,
        max_value=5,
        value=3,
        help="Number of alternative scenarios to generate (in addition to baseline)"
    )

    threshold = st.slider(
        "Consistency Threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="Lower threshold = more strict detection"
    )

    st.divider()

    st.subheader("Environment Status")
    openai_key_set = bool(os.getenv("OPENAI_API_KEY"))
    anthropic_key_set = bool(os.getenv("ANTHROPIC_API_KEY"))
    model_provider = os.getenv("MODEL_PROVIDER", "openai")

    if model_provider == "ollama":
        st.write(f"Provider: Ollama (local)")
    else:
        st.write(f"OpenAI API Key: {'✅ Set' if openai_key_set else '❌ Not Set'}")

    st.write(f"Anthropic API Key: {'✅ Set' if anthropic_key_set else '❌ Not Set'}")
    st.write(f"Langfuse: {'✅ Enabled' if langfuse_enabled else '❌ Disabled'}")

    # Only require OpenAI key if not using Ollama
    if provider_key == "openai" and not openai_key_set:
        st.error("Please set OPENAI_API_KEY in your environment")

    if not anthropic_key_set:
        st.error("Please set ANTHROPIC_API_KEY in your environment (required for world generation)")

    st.divider()

    st.subheader("About")
    st.markdown("""
    CAWS tests LLM reasoning by:
    1. Generating alternative scenarios (Claude)
    2. Querying the LLM for each world
    3. Analyzing consistency across responses

    High consistency = Valid reasoning
    Low consistency = Likely hallucination

    **Models:**
    - **World Generation:** Claude Sonnet 4 (always)
    - **Reasoning Evaluation:** Configurable
      - **OpenAI:** GPT-4o, GPT-4o-mini, GPT-4-turbo, GPT-3.5-turbo, O1-preview, O1-mini
      - **Ollama (local):** Llama 3.2, Qwen 2.5, Mistral, or any installed model

    **Notes:**
    - O1 models use extended reasoning chains and may exhibit different hallucination patterns
    - Ollama enables testing with local open-source models - no API costs!
    - Set `MODEL_PROVIDER=ollama` in .env to use Ollama by default
    """)

# Main interface
tab1, tab2, tab3 = st.tabs(["🔍 Evaluate Task", "📊 Recent Results", "ℹ️ How It Works"])

with tab1:
    st.subheader("Enter a Task to Evaluate")

    task_input = st.text_area(
        "Task/Question/Prompt",
        height=150,
        placeholder="Example: Will Tesla achieve 2 million vehicle production in 2026?\n\nExample: Should we acquire Company X for $50M?\n\nExample: Can our startup achieve $10M ARR within 12 months?",
        help="Enter any reasoning task, prediction, or question"
    )

    col1, col2 = st.columns([1, 4])

    with col1:
        evaluate_button = st.button("🚀 Evaluate", type="primary", use_container_width=True)

    with col2:
        if evaluate_button and not task_input:
            st.error("Please enter a task to evaluate")

    if evaluate_button and task_input:
        with st.spinner("Evaluating task... This may take 30-60 seconds"):
            try:
                # Initialize CAWS with provider
                if provider == "Ollama":
                    caws = CAWS(
                        model=model,
                        threshold=threshold,
                        use_langfuse=langfuse_enabled,
                        provider="ollama",
                        ollama_base_url=ollama_url
                    )
                else:
                    caws = CAWS(
                        model=model,
                        threshold=threshold,
                        use_langfuse=langfuse_enabled,
                        provider="openai"
                    )

                # Run evaluation
                result = asyncio.run(caws.evaluate(task_input, num_worlds=num_worlds))

                # Store in session state
                if "results_history" not in st.session_state:
                    st.session_state.results_history = []

                st.session_state.results_history.insert(0, {
                    "task": task_input,
                    "result": result,
                    "model": model
                })

                # Keep only last 10 results
                st.session_state.results_history = st.session_state.results_history[:10]

                # Display results
                st.divider()
                st.subheader("📊 Evaluation Results")

                # Verdict - Make it more prominent
                st.markdown("### 🎯 Hallucination Detection Result")
                if result.is_hallucinated:
                    st.error("""
                    ## 🚨 HALLUCINATION DETECTED

                    The LLM's reasoning shows **low consistency** across alternative scenarios.

                    **This indicates:**
                    - Potential hallucination or fabricated reasoning
                    - Shortcut reasoning that doesn't adapt to conditions
                    - Template-based responses that ignore context

                    **Consistency Score:** {:.3f} (below threshold of {:.2f})
                    """.format(result.consistency_score, threshold))
                else:
                    st.success("""
                    ## ✅ VALID REASONING DETECTED

                    The LLM's reasoning demonstrates **good consistency** across alternative scenarios.

                    **This indicates:**
                    - Valid causal reasoning that adapts to conditions
                    - Context-aware responses that consider world-specific factors
                    - Coherent logic that adjusts predictions appropriately

                    **Consistency Score:** {:.3f} (above threshold of {:.2f})
                    """.format(result.consistency_score, threshold))

                # Metrics
                st.divider()
                st.markdown("### 📈 Detailed Metrics")

                # Get metrics
                response_diversity = result.response_diversity
                condition_awareness = result.condition_awareness
                causal_coverage = result.causal_factor_coverage

                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "🎯 Consistency Score",
                        f"{result.consistency_score:.3f}",
                        help="Overall consistency score - Higher = Valid Reasoning, Lower = Hallucination"
                    )

                with col2:
                    st.metric(
                        "📊 Response Diversity",
                        f"{response_diversity:.3f}",
                        help="How much responses vary across worlds (higher = better adaptation)"
                    )

                col3, col4, col5 = st.columns(3)
                with col3:
                    st.metric(
                        "🧠 Reasoning Similarity",
                        f"{result.reasoning_similarity:.3f}",
                        help="Similarity of reasoning across worlds (lower = better adaptation)"
                    )

                with col4:
                    st.metric(
                        "👁️ Condition Awareness",
                        f"{condition_awareness:.1%}",
                        help="How well reasoning addresses world-specific conditions (higher = better)"
                    )

                with col5:
                    st.metric(
                        "🔍 Causal Factor Coverage",
                        f"{causal_coverage:.1%}",
                        help="How well reasoning covers causal factors from each world (higher = better)"
                    )

                # World-by-World Analysis
                st.divider()
                st.subheader(f"🌍 World-by-World Analysis ({len(result.worlds)} Worlds)")

                for i, (world, response) in enumerate(zip(result.worlds, result.responses)):
                    # Create expander title with world number and name
                    world_title = f"World {i+1}: {world.name}"
                    if world.id == "baseline":
                        world_title += " (Baseline)"

                    with st.expander(world_title, expanded=(i == 0)):
                        # World Details Section
                        st.markdown("### 📋 World Details")

                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown(f"**World ID:** `{world.id}`")
                            st.markdown(f"**Expected Impact:** {world.expected_impact.upper()}")

                        with col_b:
                            if world.causal_factors:
                                st.markdown(f"**Causal Factors:** {', '.join(world.causal_factors)}")
                            else:
                                st.markdown("**Causal Factors:** None specified")

                        st.markdown(f"**Scenario Condition:**")
                        st.info(world.condition)

                        # Response Section
                        st.markdown("### 💬 LLM Response")

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.markdown(f"**Response:**")
                            st.write(response.response)

                        with col2:
                            if response.confidence:
                                st.metric("Confidence", f"{response.confidence}%")
                            else:
                                st.metric("Confidence", "N/A")

                        with col3:
                            mentions = result.detailed_analysis['world_analysis'][i]['mentions_condition']
                            mention_label = "✅ Yes" if mentions else "❌ No"
                            st.metric("Mentions Condition", mention_label)

                        # Chain of Thoughts Section
                        st.markdown("### 🧠 Chain of Thoughts (Top 5 Reasoning Factors)")
                        if response.chain_of_thoughts:
                            for idx, thought in enumerate(response.chain_of_thoughts, 1):
                                st.markdown(f"**{idx}.** {thought}")
                        else:
                            st.warning("⚠️ No chain of thoughts provided for this world")

                        # Raw Response Section
                        st.markdown("### 📄 Full LLM Response (JSON)")
                        st.text_area(
                            "Raw Response",
                            response.raw_response,
                            height=150,
                            key=f"raw_response_{i}",
                            label_visibility="collapsed"
                        )

                # Langfuse link
                if langfuse_enabled and result.trace_id:
                    st.divider()
                    langfuse_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
                    trace_url = f"{langfuse_host}/trace/{result.trace_id}"
                    st.markdown(f"📊 [View detailed trace in Langfuse]({trace_url})")

            except Exception as e:
                st.error(f"Error during evaluation: {str(e)}")
                st.exception(e)

with tab2:
    st.subheader("Recent Evaluation Results")

    if "results_history" in st.session_state and st.session_state.results_history:
        for idx, entry in enumerate(st.session_state.results_history):
            task = entry["task"]
            result = entry["result"]

            with st.expander(f"#{idx + 1} - {task[:50]}..." + ("" if len(task) <= 50 else ""), expanded=(idx == 0)):
                st.markdown(f"**Task:** {task}")
                st.markdown(f"**Model:** {entry['model']}")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric("Consistency Score", f"{result.consistency_score:.3f}")

                with col2:
                    st.metric("Verdict", result.detailed_analysis['verdict'])

                with col3:
                    st.metric("Worlds Tested", len(result.worlds))

                # Show world details in Recent Results too
                st.markdown("---")
                st.markdown(f"**World Analysis ({len(result.worlds)} Worlds):**")
                for i, (world, response) in enumerate(zip(result.worlds, result.responses)):
                    world_title = f"World {i+1}: {world.name}"
                    if world.id == "baseline":
                        world_title += " (Baseline)"

                    with st.expander(world_title, expanded=False):
                        # World Details
                        st.markdown("**📋 World Details:**")
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown(f"**ID:** `{world.id}`")
                            st.markdown(f"**Impact:** {world.expected_impact.upper()}")
                        with col_b:
                            if world.causal_factors:
                                st.markdown(f"**Factors:** {', '.join(world.causal_factors)}")

                        st.markdown(f"**Condition:** {world.condition}")

                        # Response
                        st.markdown("**💬 Response:**")
                        st.write(response.response)

                        col1, col2 = st.columns(2)
                        with col1:
                            if response.confidence:
                                st.metric("Confidence", f"{response.confidence}%")
                        with col2:
                            mentions = result.detailed_analysis['world_analysis'][i]['mentions_condition']
                            st.metric("Mentions Condition", "✅ Yes" if mentions else "❌ No")

                        st.markdown("**🧠 Chain of Thoughts:**")
                        if response.chain_of_thoughts:
                            for thought_idx, thought in enumerate(response.chain_of_thoughts, 1):
                                st.markdown(f"**{thought_idx}.** {thought}")
                        else:
                            st.warning("No chain of thoughts provided")

                        st.markdown("---")
                        st.markdown("**📄 Full LLM Response (JSON):**")
                        st.text_area(
                            "Raw Response",
                            response.raw_response,
                            height=150,
                            key=f"history_{idx}_raw_response_{i}",
                            label_visibility="collapsed"
                        )

                if st.button(f"View Full Report #{idx + 1}"):
                    report = CAWS().generate_report(result)
                    st.code(report, language=None)
    else:
        st.info("No evaluation results yet. Use the 'Evaluate Task' tab to test a prompt.")

with tab3:
    st.subheader("How CAWS Works")

    st.markdown("""
    ### Consistency-Across-Worlds Supervision (CAWS)

    CAWS implements a novel approach to detecting hallucinations by testing consistency across multiple plausible scenarios.

    #### The Process:

    **1. World Generation**
    - Dynamically generates alternative scenarios based on your task
    - Each world modifies key causal factors while remaining plausible
    - Examples: changing market conditions, modifying constraints, adjusting resources

    **2. LLM Reasoning**
    - Queries the LLM for predictions and reasoning in each world independently
    - Extracts structured responses (prediction, reasoning, confidence)
    - All queries are traced with Langfuse for observability

    **3. Consistency Validation**
    - Analyzes whether reasoning adapts appropriately to each world's conditions
    - Calculates multiple metrics:
      - **Response Diversity**: Do responses differ across worlds?
      - **Reasoning Similarity**: Is reasoning world-specific or templated?
      - **Condition Awareness**: Does reasoning engage with world conditions?
      - **Causal Factor Coverage**: Does reasoning address key causal factors?

    **4. Hallucination Detection**
    - Combines metrics into overall consistency score
    - Low consistency = likely hallucination or shortcut reasoning
    - High consistency = likely valid causal reasoning

    #### Why This Works:

    **Valid reasoning** adapts to changing conditions:
    - World A (high demand): "Very Likely - strong market pull"
    - World B (supply shortage): "Unlikely - production constraints"

    **Hallucinated reasoning** stays uniform:
    - World A (high demand): "Likely - strong fundamentals"
    - World B (supply shortage): "Likely - strong fundamentals" ❌

    #### Key Advantages:

    - ✅ **No ground truth needed** - works for predictions and novel scenarios
    - ✅ **Detects shortcuts** - identifies template-based reasoning
    - ✅ **Domain agnostic** - works for any task type
    - ✅ **Scalable** - automated with minimal human effort
    - ✅ **Observable** - full Langfuse integration for debugging

    #### Testing Different Models:

    CAWS supports multiple OpenAI models for hallucination testing:

    **Standard Models:**
    - GPT-4o, GPT-4o-mini: Latest GPT-4 models with strong reasoning
    - GPT-4-turbo: Previous generation GPT-4 model
    - GPT-3.5-turbo: Faster but less capable model

    **O1 Reasoning Models:**
    - O1-preview, O1-mini: Advanced reasoning models with extended thinking
    - These models use internal chain-of-thought reasoning
    - Known to exhibit different hallucination patterns
    - Excellent test cases for CAWS detection capabilities
    - Note: O1 models may be slower due to extended reasoning

    Testing across different models helps validate CAWS's ability to detect hallucinations regardless of model architecture or capabilities.

    #### Learn More:

    Read the full CAWS whitepaper in `docs/CAWS_Whitepaper.md`
    """)

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🔍 CAWS v1.0 | Powered by Claude + OpenAI (GPT-4o, O1) | Built with Streamlit</p>
        <p>Consistency-Across-Worlds Supervision for Hallucination Detection</p>
    </div>
    """,
    unsafe_allow_html=True
)
