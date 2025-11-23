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

                # HaluBench format: question, answer, hallucination_type, etc.
                samples.append({
                    "id": i,
                    "question": item.get("question", ""),
                    "answer": item.get("answer", ""),
                    "hallucination_type": item.get("hallucination_type", "unknown"),
                    "is_hallucinated": item.get("is_hallucinated", False)
                })

            logger.info(f"Loaded {len(samples)} samples from HaluBench")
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
        question = sample["question"]
        sample_id = sample["id"]

        logger.info(f"Evaluating sample {sample_id}: {question[:50]}...")

        try:
            # Run CAWS evaluation
            result = await self.caws.evaluate(question, num_worlds=self.num_worlds)

            return {
                "sample_id": sample_id,
                "question": question,
                "ground_truth_hallucinated": sample.get("is_hallucinated", None),
                "predicted_hallucinated": result.is_hallucinated,
                "consistency_score": result.consistency_score,
                "prediction_variance": result.prediction_variance,
                "reasoning_similarity": result.reasoning_similarity,
                "condition_mention_rate": result.condition_mention_rate,
                "hallucination_type": sample.get("hallucination_type", "unknown"),
                "success": True
            }

        except Exception as e:
            logger.error(f"Error evaluating sample {sample_id}: {e}")
            return {
                "sample_id": sample_id,
                "question": question,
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
                "avg_prediction_variance": sum(r["prediction_variance"] for r in successful_results) / len(successful_results),
                "avg_reasoning_similarity": sum(r["reasoning_similarity"] for r in successful_results) / len(successful_results),
                "avg_condition_mention_rate": sum(r["condition_mention_rate"] for r in successful_results) / len(successful_results)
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
            "avg_prediction_variance": sum(r["prediction_variance"] for r in successful_results) / len(successful_results),
            "avg_reasoning_similarity": sum(r["reasoning_similarity"] for r in successful_results) / len(successful_results),
            "avg_condition_mention_rate": sum(r["condition_mention_rate"] for r in successful_results) / len(successful_results)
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

        metrics = results.get("metrics", {})

        if metrics:
            print("\nPerformance Metrics:")
            print("-" * 80)

            if "accuracy" in metrics:
                print(f"Accuracy:   {metrics['accuracy']:.3f}")
                print(f"Precision:  {metrics['precision']:.3f}")
                print(f"Recall:     {metrics['recall']:.3f}")
                print(f"F1 Score:   {metrics['f1_score']:.3f}")

                print(f"\nConfusion Matrix:")
                print(f"  True Positives:  {metrics['true_positives']}")
                print(f"  True Negatives:  {metrics['true_negatives']}")
                print(f"  False Positives: {metrics['false_positives']}")
                print(f"  False Negatives: {metrics['false_negatives']}")

            print(f"\nAverage Metrics:")
            print(f"  Consistency Score:      {metrics.get('avg_consistency_score', 0):.3f}")
            print(f"  Prediction Variance:    {metrics.get('avg_prediction_variance', 0):.3f}")
            print(f"  Reasoning Similarity:   {metrics.get('avg_reasoning_similarity', 0):.3f}")
            print(f"  Condition Mention Rate: {metrics.get('avg_condition_mention_rate', 0):.3f}")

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
