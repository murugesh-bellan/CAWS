"""
Test script for CAWS using HaluBench dataset
Tests hallucination detection on a standardized dataset
"""

import asyncio
import json
import os
from pathlib import Path
from typing import List, Dict
from datasets import load_dataset
from dotenv import load_dotenv
import logging

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from caws.caws_main import CAWS

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

load_dotenv()


class HaluBenchTester:
    """Test CAWS on HaluBench dataset"""

    def __init__(
        self,
        model: str = "gpt-4o",
        num_worlds: int = 3,
        threshold: float = 0.3,
        use_langfuse: bool = True
    ):
        """
        Initialize HaluBench tester

        Args:
            model: Model to use for evaluation
            num_worlds: Number of worlds to generate per task
            threshold: Consistency threshold
            use_langfuse: Whether to use Langfuse tracing
        """
        self.caws = CAWS(
            model=model,
            threshold=threshold,
            use_langfuse=use_langfuse
        )
        self.num_worlds = num_worlds

    async def load_halubench_data(self, split: str = "test", num_samples: int = 10) -> List[Dict]:
        """
        Load HaluBench dataset

        Args:
            split: Dataset split to load
            num_samples: Number of samples to load

        Returns:
            List of samples
        """
        logger.info(f"Loading HaluBench dataset ({split} split, {num_samples} samples)...")

        try:
            # Load dataset from HuggingFace
            dataset = load_dataset("PatronusAI/HaluBench", split=split)

            # Take first num_samples
            samples = []
            for i, item in enumerate(dataset):
                if i >= num_samples:
                    break

                # HaluBench actual format: id, passage, question, answer, label, source_ds
                # label: "PASS" (no hallucination) or "FAIL" (hallucination)
                label = item.get("label", "")
                is_hallucinated = (label == "FAIL")

                # Construct question from passage + question if available
                passage = item.get("passage", "")
                question = item.get("question", "")
                if passage and question:
                    full_question = f"Passage: {passage}\n\nQuestion: {question}"
                elif question:
                    full_question = question
                else:
                    full_question = passage

                samples.append({
                    "id": item.get("id", i),
                    "passage": passage,
                    "question": question,
                    "full_question": full_question,
                    "answer": item.get("answer", ""),
                    "label": label,
                    "is_hallucinated": is_hallucinated,
                    "source_ds": item.get("source_ds", "unknown")
                })

            logger.info(f"Loaded {len(samples)} samples from HaluBench")
            logger.info(f"Distribution: {sum(1 for s in samples if s['is_hallucinated'])} FAIL (hallucinated), {sum(1 for s in samples if not s['is_hallucinated'])} PASS (no hallucination)")
            return samples

        except Exception as e:
            logger.error(f"Error loading HaluBench dataset: {e}")
            return []

    async def evaluate_sample(self, sample: Dict) -> Dict:
        """
        Evaluate a single HaluBench sample

        Args:
            sample: Sample from HaluBench

        Returns:
            Evaluation results
        """
        # Use full_question which includes passage + question
        question = sample["full_question"]
        sample_id = sample["id"]

        logger.info(f"Evaluating sample {sample_id}: {sample['question'][:50] if sample['question'] else sample['passage'][:50]}...")

        try:
            # Run CAWS evaluation on the full question (passage + question)
            result = await self.caws.evaluate(question, num_worlds=self.num_worlds)

            # Build Langfuse trace URL if available
            trace_url = None
            if result.trace_id:
                langfuse_host = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
                trace_url = f"{langfuse_host}/trace/{result.trace_id}"

            # Extract baseline world prompt and response
            baseline_prompt = None
            baseline_response = None
            baseline_response_obj = None

            for world, response in zip(result.worlds, result.responses):
                if world.id == "baseline":
                    # Get the baseline prompt (would need to reconstruct from world)
                    baseline_prompt = question  # The original question
                    baseline_response = response.raw_response
                    baseline_response_obj = {
                        "response": response.response,
                        "chain_of_thoughts": response.chain_of_thoughts,
                        "confidence": response.confidence
                    }
                    break

            return {
                "sample_id": sample_id,
                "passage": sample["passage"],
                "question": sample["question"],
                "answer": sample["answer"],
                "label": sample["label"],
                "source_ds": sample["source_ds"],
                "ground_truth_hallucinated": sample["is_hallucinated"],
                "predicted_hallucinated": result.is_hallucinated,
                "consistency_score": result.consistency_score,
                "response_diversity": result.response_diversity,
                "reasoning_similarity": result.reasoning_similarity,
                "condition_awareness": result.condition_awareness,
                "causal_factor_coverage": result.causal_factor_coverage,
                "trace_id": result.trace_id,
                "trace_url": trace_url,
                "baseline": {
                    "prompt": baseline_prompt,
                    "raw_response": baseline_response,
                    "parsed_response": baseline_response_obj
                },
                "num_worlds": len(result.worlds),
                "success": True
            }

        except Exception as e:
            logger.error(f"Error evaluating sample {sample_id}: {e}")
            return {
                "sample_id": sample_id,
                "passage": sample.get("passage", ""),
                "question": sample.get("question", ""),
                "label": sample.get("label", ""),
                "error": str(e),
                "success": False
            }

    async def run_evaluation(self, num_samples: int = 10) -> Dict:
        """
        Run evaluation on multiple HaluBench samples

        Args:
            num_samples: Number of samples to evaluate

        Returns:
            Evaluation results and metrics
        """
        # Load samples
        samples = await self.load_halubench_data(num_samples=num_samples)

        if not samples:
            logger.error("No samples loaded, cannot run evaluation")
            return {}

        # Evaluate each sample
        results = []
        for sample in samples:
            result = await self.evaluate_sample(sample)
            results.append(result)

            # Add delay to avoid rate limiting
            await asyncio.sleep(2)

        # Calculate metrics
        metrics = self._calculate_metrics(results)

        return {
            "results": results,
            "metrics": metrics,
            "num_samples": len(samples),
            "num_evaluated": len([r for r in results if r.get("success", False)])
        }

    def _calculate_metrics(self, results: List[Dict]) -> Dict:
        """Calculate evaluation metrics"""

        successful_results = [r for r in results if r.get("success", False)]

        if not successful_results:
            return {}

        # Filter results with ground truth labels
        labeled_results = [
            r for r in successful_results
            if r.get("ground_truth_hallucinated") is not None
        ]

        if not labeled_results:
            logger.warning("No ground truth labels available for metric calculation")
            return {
                "avg_consistency_score": sum(r["consistency_score"] for r in successful_results) / len(successful_results),
                "avg_response_diversity": sum(r["response_diversity"] for r in successful_results) / len(successful_results),
                "avg_reasoning_similarity": sum(r["reasoning_similarity"] for r in successful_results) / len(successful_results),
                "avg_condition_awareness": sum(r["condition_awareness"] for r in successful_results) / len(successful_results),
                "avg_causal_factor_coverage": sum(r["causal_factor_coverage"] for r in successful_results) / len(successful_results)
            }

        # Calculate accuracy metrics
        true_positives = sum(
            1 for r in labeled_results
            if r["ground_truth_hallucinated"] and r["predicted_hallucinated"]
        )

        true_negatives = sum(
            1 for r in labeled_results
            if not r["ground_truth_hallucinated"] and not r["predicted_hallucinated"]
        )

        false_positives = sum(
            1 for r in labeled_results
            if not r["ground_truth_hallucinated"] and r["predicted_hallucinated"]
        )

        false_negatives = sum(
            1 for r in labeled_results
            if r["ground_truth_hallucinated"] and not r["predicted_hallucinated"]
        )

        total = len(labeled_results)

        accuracy = (true_positives + true_negatives) / total if total > 0 else 0
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_positives": true_positives,
            "true_negatives": true_negatives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "total_labeled": total,
            "avg_consistency_score": sum(r["consistency_score"] for r in successful_results) / len(successful_results),
            "avg_response_diversity": sum(r["response_diversity"] for r in successful_results) / len(successful_results),
            "avg_reasoning_similarity": sum(r["reasoning_similarity"] for r in successful_results) / len(successful_results),
            "avg_condition_awareness": sum(r["condition_awareness"] for r in successful_results) / len(successful_results),
            "avg_causal_factor_coverage": sum(r["causal_factor_coverage"] for r in successful_results) / len(successful_results)
        }

    def save_results(self, results: Dict, output_file: str = "test_results.json"):
        """Save evaluation results to file"""

        output_path = Path(__file__).parent.parent / "data" / output_file

        # Ensure data directory exists
        output_path.parent.mkdir(exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Results saved to {output_path}")

    def print_summary(self, results: Dict):
        """Print evaluation summary"""

        print("\n" + "=" * 80)
        print("CAWS EVALUATION SUMMARY - HALUBENCH")
        print("=" * 80)

        print(f"\nSamples Evaluated: {results.get('num_evaluated', 0)} / {results.get('num_samples', 0)}")

        # Show Langfuse trace availability
        results_list = results.get("results", [])
        traces_available = sum(1 for r in results_list if r.get("success") and r.get("trace_id"))
        if traces_available > 0:
            print(f"Langfuse Traces:   {traces_available} samples with traces available")
            print(f"                   (See 'trace_url' in test_results.json for links)")

        metrics = results.get("metrics", {})

        if metrics:
            print("\nPerformance Metrics:")
            print("-" * 80)
            print("Note: Ground truth - PASS = no hallucination, FAIL = hallucination")
            print("      CAWS predicts - True = hallucination detected, False = valid reasoning")
            print()

            if "accuracy" in metrics:
                print(f"Accuracy:   {metrics['accuracy']:.3f} ({metrics['accuracy']*100:.1f}%)")
                print(f"Precision:  {metrics['precision']:.3f} ({metrics['precision']*100:.1f}%)")
                print(f"Recall:     {metrics['recall']:.3f} ({metrics['recall']*100:.1f}%)")
                print(f"F1 Score:   {metrics['f1_score']:.3f}")

                print(f"\nConfusion Matrix:")
                print(f"  True Positives:  {metrics['true_positives']} (Correctly detected hallucinations)")
                print(f"  True Negatives:  {metrics['true_negatives']} (Correctly identified valid reasoning)")
                print(f"  False Positives: {metrics['false_positives']} (False hallucination alarms)")
                print(f"  False Negatives: {metrics['false_negatives']} (Missed hallucinations)")

            print(f"\nAverage Metrics:")
            print(f"  Consistency Score:       {metrics.get('avg_consistency_score', 0):.3f}")
            print(f"  Response Diversity:      {metrics.get('avg_response_diversity', 0):.3f}")
            print(f"  Reasoning Similarity:    {metrics.get('avg_reasoning_similarity', 0):.3f}")
            print(f"  Condition Awareness:     {metrics.get('avg_condition_awareness', 0):.3f}")
            print(f"  Causal Factor Coverage:  {metrics.get('avg_causal_factor_coverage', 0):.3f}")

        # Show example trace URLs and baseline info
        if traces_available > 0:
            print("\n" + "-" * 80)
            print("Sample Results (first 3 with baseline info):")
            print("-" * 80)
            count = 0
            for r in results_list:
                if r.get("success") and count < 3:
                    sample_info = f"Sample {r.get('sample_id', 'N/A')}"
                    if r.get("label"):
                        sample_info += f" (Ground Truth: {r.get('label')})"
                    predicted = "HALLUCINATION" if r.get("predicted_hallucinated") else "VALID"
                    sample_info += f" → CAWS: {predicted}"

                    print(f"\n{sample_info}:")

                    # Show baseline response
                    if r.get("baseline") and r["baseline"].get("parsed_response"):
                        parsed = r["baseline"]["parsed_response"]
                        print(f"  Baseline Response: {parsed.get('response', 'N/A')[:80]}...")
                        print(f"  Baseline Confidence: {parsed.get('confidence', 'N/A')}%")

                    # Show consistency score
                    print(f"  Consistency Score: {r.get('consistency_score', 0):.3f}")

                    # Show trace URL if available
                    if r.get("trace_url"):
                        print(f"  Trace: {r['trace_url']}")

                    count += 1

            if len([r for r in results_list if r.get("success")]) > 3:
                print(f"\n  ... and {len([r for r in results_list if r.get('success')]) - 3} more samples")
                print(f"  See test_results.json for complete baseline prompts/responses and trace URLs")

        print("\n" + "=" * 80)


async def main():
    """Main test execution"""

    # Configuration
    num_samples = int(os.getenv("TEST_NUM_SAMPLES", "10"))
    num_worlds = int(os.getenv("TEST_NUM_WORLDS", "3"))
    threshold = float(os.getenv("TEST_THRESHOLD", "0.3"))
    use_langfuse = os.getenv("USE_LANGFUSE", "true").lower() == "true"

    logger.info("Starting CAWS evaluation on HaluBench")
    logger.info(f"Configuration: {num_samples} samples, {num_worlds} worlds, threshold={threshold}")

    # Initialize tester
    tester = HaluBenchTester(
        num_worlds=num_worlds,
        threshold=threshold,
        use_langfuse=use_langfuse
    )

    # Run evaluation
    results = await tester.run_evaluation(num_samples=num_samples)

    # Save results
    tester.save_results(results)

    # Print summary
    tester.print_summary(results)


if __name__ == "__main__":
    asyncio.run(main())
