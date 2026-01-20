import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.processing.batch_processor import BatchProcessor
import pandas as pd


def run_benchmark():
    print(f"\n{'='*80}")
    print("MODEL BENCHMARKING SYSTEM")
    print(f"{'='*80}\n")
    
    from src.benchmarking.model_benchmark import ModelBenchmark
    
    benchmark = ModelBenchmark()
    
    models = {
        'Llama-3.2-3B': 'data/outputs/gpu_batch_results_llama.json',
        'Qwen-2.5-VL-7B': 'data/outputs/gpu_batch_results_qwen.json',
        'PaddleOCR': 'data/outputs/ocr_batch_results.json'
    }
    
    missing_files = [f"{name}: {path}" for name, path in models.items() if not Path(path).exists()]
    
    if missing_files:
        print("Missing result files:")
        for missing in missing_files:
            print(f"   {missing}")
        print("\nPlease run batch processing for all models first.")
        return
    
    print("Found all model result files\n")
    
    print(f"{'='*80}")
    print("Running Benchmarks")
    print(f"{'='*80}")
    
    for model_name, filepath in models.items():
        benchmark.benchmark_model(filepath, model_name)
    
    print(f"\n{'='*80}")
    print("Generating Comparison Table")
    print(f"{'='*80}\n")
    
    df = benchmark.generate_comparison_table()
    
    print("\nMODEL PERFORMANCE COMPARISON")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    csv_path = "data/outputs/model_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n✓ Comparison table saved to: {csv_path}")
    
    print(f"\n{'='*80}")
    print("Generating Detailed Reports")
    print(f"{'='*80}\n")
    
    report_path = benchmark.generate_detailed_report("data/outputs/benchmark_report.txt")
    latex_path = benchmark.export_latex_table("data/outputs/model_comparison.tex")
    
    print(f"\n{'='*80}")
    print("KEY FINDINGS")
    print(f"{'='*80}\n")
    
    best_success_rate = df.loc[df['Success Rate (%)'].idxmax()]
    best_field_acc = df.loc[df['Avg Field Acc (%)'].idxmax()]
    best_table = df.loc[df['Totals Match (%)'].idxmax()]
    lowest_hallucination = df.loc[df['Hallucination Rate'].idxmin()]
    
    print(f"Best Overall Success Rate: {best_success_rate['Model']} ({best_success_rate['Success Rate (%)']}%)")
    print(f"Best Field Accuracy: {best_field_acc['Model']} ({best_field_acc['Avg Field Acc (%)']}%)")
    print(f"Best Table Extraction: {best_table['Model']} ({best_table['Totals Match (%)']}%)")
    print(f"Lowest Hallucination: {lowest_hallucination['Model']} ({lowest_hallucination['Hallucination Rate']})")
    
    print(f"\n{'='*80}")
    print("RECOMMENDATIONS")
    print(f"{'='*80}\n")
    
    df['Overall Score'] = (
        df['Success Rate (%)'] * 0.3 +
        df['Avg Field Acc (%)'] * 0.4 +
        df['Totals Match (%)'] * 0.2 +
        (100 - df['Hallucination Rate'] * 10) * 0.1
    )
    
    best_overall = df.loc[df['Overall Score'].idxmax()]
    
    print(f"Recommended Model: {best_overall['Model']}")
    print(f"  Overall Score: {best_overall['Overall Score']:.2f}/100")
    print(f"  Success Rate: {best_overall['Success Rate (%)']}%")
    print(f"  Field Accuracy: {best_overall['Avg Field Acc (%)']}%")
    print(f"  Table Match: {best_overall['Totals Match (%)']}%")
    
    print(f"\n{'='*80}")
    print("Benchmark Complete")
    print(f"{'='*80}\n")
    
    print("Generated Files:")
    print(f"  1. CSV Table: {csv_path}")
    print(f"  2. Detailed Report: {report_path}")
    print(f"  3. LaTeX Table: {latex_path}")
    print()


if __name__ == "__main__":
    run_benchmark()
