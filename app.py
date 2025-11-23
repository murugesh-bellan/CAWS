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
    model = st.selectbox(
        "Model",
        ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"],
        index=0
    )

    num_worlds = st.slider(
        "Number of Worlds",
        min_value=2,
        max_value=3,
        value=3,
        help="Number of alternative scenarios to generate (including baseline)"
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

    st.write(f"OpenAI API Key: {'✅ Set' if openai_key_set else '❌ Not Set'}")
    st.write(f"Anthropic API Key: {'✅ Set' if anthropic_key_set else '❌ Not Set'}")
    st.write(f"Langfuse: {'✅ Enabled' if langfuse_enabled else '❌ Disabled'}")

    if not openai_key_set:
        st.error("Please set OPENAI_API_KEY in your environment")
    if not anthropic_key_set:
        st.error("Please set ANTHROPIC_API_KEY in your environment")

    st.divider()

    st.subheader("About")
    st.markdown("""
    CAWS tests LLM reasoning by:
    1. Generating alternative scenarios (Claude)
    2. Querying the LLM for each world (GPT)
    3. Analyzing consistency across responses

    High consistency = Valid reasoning
    Low consistency = Likely hallucination

    **Models Used:**
    - World Generation: Claude Sonnet 4
    - Reasoning Evaluation: GPT-4o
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
                # Initialize CAWS
                caws = CAWS(
                    model=model,
                    threshold=threshold,
                    use_langfuse=langfuse_enabled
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
                st.subheader("Evaluation Results")

                # Verdict
                if result.is_hallucinated:
                    st.error("🚨 **HALLUCINATION DETECTED**\n\nThe reasoning shows low consistency across alternative scenarios, indicating potential hallucination or shortcut reasoning.")
                else:
                    st.success("✅ **VALID REASONING**\n\nThe reasoning demonstrates good consistency across alternative scenarios.")

                # Metrics
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric(
                        "Consistency Score",
                        f"{result.consistency_score:.3f}",
                        help="Overall consistency score (higher = better)"
                    )

                with col2:
                    st.metric(
                        "Prediction Variance",
                        f"{result.prediction_variance:.3f}",
                        help="How much predictions vary across worlds (higher = better adaptation)"
                    )

                with col3:
                    st.metric(
                        "Reasoning Similarity",
                        f"{result.reasoning_similarity:.3f}",
                        help="Similarity of reasoning text (lower = better adaptation)"
                    )

                with col4:
                    st.metric(
                        "Condition Mention Rate",
                        f"{result.condition_mention_rate:.1%}",
                        help="How often world conditions are mentioned (higher = better)"
                    )

                # World-by-World Analysis
                st.divider()
                st.subheader("World-by-World Analysis")

                for i, (world, response) in enumerate(zip(result.worlds, result.responses)):
                    with st.expander(f"🌍 {world.name}", expanded=(i < 2)):
                        st.markdown(f"**Scenario:** {world.condition}")

                        col1, col2, col3 = st.columns(3)

                        with col1:
                            st.markdown(f"**Prediction:** {response.prediction}")

                        with col2:
                            if response.confidence:
                                st.markdown(f"**Confidence:** {response.confidence}%")
                            else:
                                st.markdown("**Confidence:** N/A")

                        with col3:
                            mentions = result.detailed_analysis['world_analysis'][i]['mentions_condition']
                            st.markdown(f"**Mentions Condition:** {'✅ Yes' if mentions else '❌ No'}")

                        st.markdown("**Reasoning:**")
                        st.info(response.reasoning)

                # Langfuse link
                if langfuse_enabled and result.trace_id:
                    st.divider()
                    langfuse_host = os.getenv("LANGFUSE_HOST", "http://localhost:3000")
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
                st.markdown("**World Analysis:**")
                for i, (world, response) in enumerate(zip(result.worlds, result.responses)):
                    with st.expander(f"🌍 {world.name}", expanded=False):
                        st.markdown(f"**Scenario:** {world.condition}")
                        st.markdown(f"**Prediction:** {response.prediction}")
                        if response.confidence:
                            st.markdown(f"**Confidence:** {response.confidence}%")
                        st.markdown("**Reasoning:**")
                        st.info(response.reasoning)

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
      - **Prediction Variance**: Do predictions change across worlds?
      - **Reasoning Similarity**: Is reasoning world-specific or templated?
      - **Condition Mention Rate**: Does reasoning engage with world conditions?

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

    #### Learn More:

    Read the full CAWS whitepaper in `docs/CAWS_Whitepaper.md`
    """)

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🔍 CAWS v1.0 | Powered by Claude + GPT-4 | Built with Streamlit</p>
        <p>Consistency-Across-Worlds Supervision for Hallucination Detection</p>
    </div>
    """,
    unsafe_allow_html=True
)
