"""
Evaluation Module
Comprehensive evaluation and comparison of different models
"""

import numpy as np
from pathlib import Path
import logging
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
import pandas as pd
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def calculate_wer(reference: str, hypothesis: str) -> float:
    """
    Calculate Word Error Rate (WER)
    
    WER = (S + D + I) / N
    where S=substitutions, D=deletions, I=insertions, N=number of words in reference
    
    Args:
        reference: Ground truth sentence
        hypothesis: Predicted sentence
        
    Returns:
        wer: Word error rate (0-1)
    """
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    
    # Dynamic programming for edit distance
    d = np.zeros((len(ref_words) + 1, len(hyp_words) + 1))
    
    for i in range(len(ref_words) + 1):
        d[i][0] = i
    for j in range(len(hyp_words) + 1):
        d[0][j] = j
    
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            if ref_words[i-1] == hyp_words[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                substitution = d[i-1][j-1] + 1
                insertion = d[i][j-1] + 1
                deletion = d[i-1][j] + 1
                d[i][j] = min(substitution, insertion, deletion)
    
    if len(ref_words) == 0:
        return 1.0 if len(hyp_words) > 0 else 0.0
    
    return d[len(ref_words)][len(hyp_words)] / len(ref_words)


def calculate_cer(reference: str, hypothesis: str) -> float:
    """
    Calculate Character Error Rate (CER)
    Similar to WER but at character level
    
    Args:
        reference: Ground truth sentence
        hypothesis: Predicted sentence
        
    Returns:
        cer: Character error rate (0-1)
    """
    ref_chars = list(reference.lower().replace(' ', ''))
    hyp_chars = list(hypothesis.lower().replace(' ', ''))
    
    # Edit distance at character level
    d = np.zeros((len(ref_chars) + 1, len(hyp_chars) + 1))
    
    for i in range(len(ref_chars) + 1):
        d[i][0] = i
    for j in range(len(hyp_chars) + 1):
        d[0][j] = j
    
    for i in range(1, len(ref_chars) + 1):
        for j in range(1, len(hyp_chars) + 1):
            if ref_chars[i-1] == hyp_chars[j-1]:
                d[i][j] = d[i-1][j-1]
            else:
                d[i][j] = min(d[i-1][j-1] + 1,  # substitution
                            d[i][j-1] + 1,        # insertion
                            d[i-1][j] + 1)        # deletion
    
    if len(ref_chars) == 0:
        return 1.0 if len(hyp_chars) > 0 else 0.0
    
    return d[len(ref_chars)][len(hyp_chars)] / len(ref_chars)


class ModelEvaluator:
    """
    Comprehensive model evaluation with multiple metrics
    """
    
    def __init__(self):
        self.results = {}
    
    def evaluate_predictions(self, y_true: List[str], y_pred: List[str], 
                           model_name: str = "Model") -> Dict:
        """
        Evaluate predictions with multiple metrics
        
        Args:
            y_true: Ground truth labels
            y_pred: Predicted labels
            model_name: Name of the model
            
        Returns:
            metrics: Dictionary of evaluation metrics
        """
        # Exact match accuracy
        accuracy = accuracy_score(y_true, y_pred)
        
        # Word Error Rate
        wer_scores = [calculate_wer(true, pred) for true, pred in zip(y_true, y_pred)]
        avg_wer = np.mean(wer_scores)
        
        # Character Error Rate
        cer_scores = [calculate_cer(true, pred) for true, pred in zip(y_true, y_pred)]
        avg_cer = np.mean(cer_scores)
        
        # Confusion matrix
        unique_labels = sorted(set(y_true + y_pred))
        cm = confusion_matrix(y_true, y_pred, labels=unique_labels)
        
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy,
            'word_error_rate': avg_wer,
            'character_error_rate': avg_cer,
            'confusion_matrix': cm,
            'labels': unique_labels,
            'n_samples': len(y_true),
            'predictions': list(zip(y_true, y_pred))
        }
        
        self.results[model_name] = metrics
        
        logger.info(f"\n{model_name} Results:")
        logger.info(f"  Accuracy: {accuracy:.4f}")
        logger.info(f"  Word Error Rate: {avg_wer:.4f}")
        logger.info(f"  Character Error Rate: {avg_cer:.4f}")
        
        return metrics
    
    def compare_models(self, results_dict: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare multiple models
        
        Args:
            results_dict: Dictionary mapping model names to their evaluation results
            
        Returns:
            comparison_df: DataFrame comparing all models
        """
        comparison_data = []
        
        for model_name, metrics in results_dict.items():
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'WER': metrics['word_error_rate'],
                'CER': metrics['character_error_rate'],
                'Samples': metrics['n_samples']
            })
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('Accuracy', ascending=False)
        
        return df
    
    def visualize_confusion_matrix(self, metrics: Dict, output_path: str = None):
        """
        Visualize confusion matrix
        """
        cm = metrics['confusion_matrix']
        labels = metrics['labels']
        
        plt.figure(figsize=(12, 10))
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Normalized Count'})
        
        plt.title(f'Confusion Matrix - {metrics["model_name"]}\nAccuracy: {metrics["accuracy"]:.2%}',
                 fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved confusion matrix to {output_path}")
        else:
            plt.show()
    
    def visualize_error_analysis(self, metrics: Dict, output_path: str = None):
        """
        Analyze and visualize prediction errors
        """
        predictions = metrics['predictions']
        
        # Find errors
        errors = [(true, pred) for true, pred in predictions if true != pred]
        
        if not errors:
            logger.info("No errors to analyze - perfect predictions!")
            return
        
        # Calculate WER and CER for each error
        error_analysis = []
        for true, pred in errors:
            wer = calculate_wer(true, pred)
            cer = calculate_cer(true, pred)
            error_analysis.append({
                'True': true,
                'Predicted': pred,
                'WER': wer,
                'CER': cer
            })
        
        df = pd.DataFrame(error_analysis)
        df = df.sort_values('WER', ascending=False)
        
        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # WER distribution
        axes[0].hist(df['WER'], bins=20, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('Word Error Rate')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('Distribution of WER for Errors')
        axes[0].axvline(df['WER'].mean(), color='red', linestyle='--', 
                       label=f'Mean: {df["WER"].mean():.2f}')
        axes[0].legend()
        
        # CER distribution
        axes[1].hist(df['CER'], bins=20, edgecolor='black', alpha=0.7, color='orange')
        axes[1].set_xlabel('Character Error Rate')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of CER for Errors')
        axes[1].axvline(df['CER'].mean(), color='red', linestyle='--',
                       label=f'Mean: {df["CER"].mean():.2f}')
        axes[1].legend()
        
        plt.suptitle(f'Error Analysis - {metrics["model_name"]}\n'
                    f'Total Errors: {len(errors)} / {metrics["n_samples"]} '
                    f'({len(errors)/metrics["n_samples"]:.1%})',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved error analysis to {output_path}")
        else:
            plt.show()
        
        # Print worst errors
        print("\nWorst Predictions (Highest WER):")
        print(df.head(10).to_string(index=False))
    
    def plot_model_comparison(self, comparison_df: pd.DataFrame, output_path: str = None):
        """
        Create bar plot comparing different models
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        metrics = ['Accuracy', 'WER', 'CER']
        colors = ['green', 'red', 'orange']
        
        for idx, (metric, color) in enumerate(zip(metrics, colors)):
            ax = axes[idx]
            
            bars = ax.bar(comparison_df['Model'], comparison_df[metric], 
                         color=color, alpha=0.7, edgecolor='black')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=10)
            
            ax.set_ylabel(metric, fontsize=12)
            ax.set_xlabel('Model', fontsize=12)
            ax.set_title(f'{metric} Comparison', fontsize=13, fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
            
            # Add horizontal line for reference
            if metric == 'Accuracy':
                ax.axhline(y=0.8, color='gray', linestyle='--', alpha=0.5, label='80% baseline')
                ax.legend()
        
        plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved model comparison to {output_path}")
        else:
            plt.show()


def benchmark_inference_speed(predictor, test_videos: List[str], n_runs: int = 3) -> Dict:
    """
    Benchmark inference speed
    
    Args:
        predictor: Trained predictor
        test_videos: List of test video paths
        n_runs: Number of runs for averaging
        
    Returns:
        benchmark_results: Dictionary with timing statistics
    """
    logger.info(f"Benchmarking inference speed on {len(test_videos)} videos...")
    
    times = []
    
    for run in range(n_runs):
        run_times = []
        for video_path in test_videos:
            start_time = time.time()
            try:
                _ = predictor.predict_from_video(video_path)
                elapsed = time.time() - start_time
                run_times.append(elapsed)
            except Exception as e:
                logger.error(f"Error in benchmark: {e}")
        
        times.extend(run_times)
    
    results = {
        'mean_time': np.mean(times),
        'std_time': np.std(times),
        'min_time': np.min(times),
        'max_time': np.max(times),
        'total_videos': len(test_videos) * n_runs
    }
    
    logger.info(f"\nInference Speed Benchmark:")
    logger.info(f"  Mean time per video: {results['mean_time']:.3f}s")
    logger.info(f"  Std deviation: {results['std_time']:.3f}s")
    logger.info(f"  Min time: {results['min_time']:.3f}s")
    logger.info(f"  Max time: {results['max_time']:.3f}s")
    
    return results


if __name__ == "__main__":
    import sys
    import pickle
    from predict import LipReadingPredictor
    
    if len(sys.argv) < 3:
        print("Usage: python evaluate.py <model1.pkl> <model2.pkl> ... <test_dir>")
        sys.exit(1)
    
    test_dir = Path(sys.argv[-1])
    model_paths = sys.argv[1:-1]
    
    # Load test videos and ground truth
    test_videos = list(test_dir.glob("*.mp4"))
    
    evaluator = ModelEvaluator()
    all_results = {}
    
    # Evaluate each model
    for model_path in model_paths:
        model_name = Path(model_path).stem
        logger.info(f"\nEvaluating {model_name}...")
        
        predictor = LipReadingPredictor(model_path)
        
        y_true = []
        y_pred = []
        
        for video_path in test_videos:
            # Extract ground truth from filename
            parts = video_path.stem.split('_')
            label_parts = [p for p in parts if not p.isdigit() and p not in ['test', 'val']]
            ground_truth = ' '.join(label_parts)
            
            try:
                prediction = predictor.predict_from_video(str(video_path))
                y_true.append(ground_truth)
                y_pred.append(prediction)
            except Exception as e:
                logger.error(f"Error on {video_path}: {e}")
        
        # Evaluate
        metrics = evaluator.evaluate_predictions(y_true, y_pred, model_name)
        all_results[model_name] = metrics
        
        # Visualize
        output_dir = Path("evaluation_results")
        output_dir.mkdir(exist_ok=True)
        
        evaluator.visualize_confusion_matrix(metrics, 
                                            output_dir / f"{model_name}_confusion.png")
        evaluator.visualize_error_analysis(metrics,
                                          output_dir / f"{model_name}_errors.png")
    
    # Compare models
    comparison_df = evaluator.compare_models(all_results)
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    print(comparison_df.to_string(index=False))
    
    evaluator.plot_model_comparison(comparison_df, 
                                   Path("evaluation_results") / "model_comparison.png")