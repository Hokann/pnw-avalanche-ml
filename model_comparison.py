#!/usr/bin/env python3
"""
Final Model Comparison: RF vs SVM vs XGBoost
Compare optimized performance of all three algorithms
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def load_optimization_results():
    """Load results from individual model optimization runs"""
    results_path = Path('../results')
    
    model_results = {}
    
    # Load each model's results
    for model_name in ['random_forest', 'svm', 'xgboost']:
        file_path = results_path / f'{model_name}_optimization.csv'
        
        if file_path.exists():
            df = pd.read_csv(file_path)
            model_results[model_name] = df
            print(f"Loaded {model_name} results: {len(df)} experiments")
        else:
            print(f"Warning: {model_name} results not found at {file_path}")
    
    return model_results

def create_comparison_summary(model_results):
    """Create summary comparison across all models"""
    all_results = []
    
    for model_name, results_df in model_results.items():
        # Get best result for each sampling strategy
        for sampling in results_df['sampling_strategy'].unique():
            subset = results_df[results_df['sampling_strategy'] == sampling]
            best_idx = subset['recall'].idxmax()
            best_result = subset.loc[best_idx].copy()
            
            # Add model identifier
            best_result['algorithm'] = model_name.replace('_', ' ').title()
            all_results.append(best_result)
    
    comparison_df = pd.DataFrame(all_results)
    
    # Clean up model names
    comparison_df['algorithm'] = comparison_df['algorithm'].replace({
        'Random Forest': 'Random Forest',
        'Svm': 'SVM', 
        'Xgboost': 'XGBoost'
    })
    
    return comparison_df

def create_performance_plots(comparison_df):
    """Create visualization plots for model comparison"""
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Recall by Algorithm and Sampling
    ax1 = axes[0, 0]
    pivot_recall = comparison_df.pivot(index='algorithm', columns='sampling_strategy', values='recall')
    sns.heatmap(pivot_recall, annot=True, fmt='.3f', cmap='Reds', ax=ax1)
    ax1.set_title('Dangerous Recall by Algorithm and Sampling Strategy')
    ax1.set_ylabel('Algorithm')
    
    # Plot 2: Accuracy vs Recall Scatter
    ax2 = axes[0, 1]
    for sampling in comparison_df['sampling_strategy'].unique():
        subset = comparison_df[comparison_df['sampling_strategy'] == sampling]
        ax2.scatter(subset['accuracy'], subset['recall'], 
                   label=sampling, s=100, alpha=0.7)
        
        # Add algorithm labels
        for _, row in subset.iterrows():
            ax2.annotate(row['algorithm'], 
                        (row['accuracy'], row['recall']), 
                        xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    ax2.set_xlabel('Accuracy')
    ax2.set_ylabel('Dangerous Recall')
    ax2.set_title('Accuracy vs Recall Trade-off')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: F1-Score Comparison
    ax3 = axes[1, 0]
    pivot_f1 = comparison_df.pivot(index='algorithm', columns='sampling_strategy', values='f1_score')
    sns.heatmap(pivot_f1, annot=True, fmt='.3f', cmap='Blues', ax=ax3)
    ax3.set_title('F1-Score by Algorithm and Sampling Strategy')
    ax3.set_ylabel('Algorithm')
    
    # Plot 4: Overall Performance Radar (Best Models)
    ax4 = axes[1, 1]
    
    # Get best model for each algorithm
    best_models = comparison_df.loc[comparison_df.groupby('algorithm')['recall'].idxmax()]
    
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    x_pos = np.arange(len(metrics))
    width = 0.25
    
    for i, (_, model) in enumerate(best_models.iterrows()):
        values = [model[metric] for metric in metrics]
        ax4.bar(x_pos + i * width, values, width, 
               label=f"{model['algorithm']} + {model['sampling_strategy']}")
    
    ax4.set_xlabel('Metrics')
    ax4.set_ylabel('Score')
    ax4.set_title('Best Model Performance by Algorithm')
    ax4.set_xticks(x_pos + width)
    ax4.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../plots/final_model_comparison.png', dpi=300, bbox_inches='tight')
    print("Final comparison plots saved to: ../plots/final_model_comparison.png")
    
    return fig

def analyze_results(comparison_df):
    """Analyze and rank the models"""
    print("\nFINAL MODEL COMPARISON ANALYSIS")
    print("=" * 60)
    
    # Overall best model by recall (safety focus)
    best_overall = comparison_df.loc[comparison_df['recall'].idxmax()]
    print(f"\nBEST OVERALL MODEL (Highest Dangerous Recall):")
    print(f"Algorithm: {best_overall['algorithm']}")
    print(f"Sampling: {best_overall['sampling_strategy']}")
    print(f"Dangerous Recall: {best_overall['recall']:.4f}")
    print(f"Accuracy: {best_overall['accuracy']:.4f}")
    print(f"F1-Score: {best_overall['f1_score']:.4f}")
    
    # Best by algorithm
    print(f"\nBEST MODEL BY ALGORITHM:")
    print("-" * 40)
    for algorithm in comparison_df['algorithm'].unique():
        subset = comparison_df[comparison_df['algorithm'] == algorithm]
        best = subset.loc[subset['recall'].idxmax()]
        print(f"{algorithm:12s}: {best['recall']:.4f} recall "
              f"({best['sampling_strategy']}) - "
              f"Acc: {best['accuracy']:.4f}")
    
    # Sampling strategy impact
    print(f"\nSAMPLING STRATEGY ANALYSIS:")
    print("-" * 40)
    sampling_summary = comparison_df.groupby('sampling_strategy').agg({
        'recall': ['mean', 'max'],
        'accuracy': ['mean', 'max'],
        'f1_score': ['mean', 'max']
    }).round(4)
    
    for sampling in comparison_df['sampling_strategy'].unique():
        subset = comparison_df[comparison_df['sampling_strategy'] == sampling]
        print(f"{sampling:12s}: Avg Recall={subset['recall'].mean():.4f}, "
              f"Max Recall={subset['recall'].max():.4f}")
    
    # Create ranking score (weighted by recall for safety)
    comparison_df['safety_score'] = (
        comparison_df['recall'] * 0.5 +  # Weight recall heavily for safety
        comparison_df['accuracy'] * 0.3 +
        comparison_df['f1_score'] * 0.2
    )
    
    print(f"\nRANKED BY SAFETY SCORE (Weighted by Recall):")
    print("-" * 60)
    ranked = comparison_df.sort_values('safety_score', ascending=False)
    for i, (_, row) in enumerate(ranked.iterrows()):
        print(f"{i+1}. {row['algorithm']} + {row['sampling_strategy']:12s}: "
              f"Score={row['safety_score']:.4f} "
              f"(Rec: {row['recall']:.4f}, Acc: {row['accuracy']:.4f})")
    
    return ranked

def main():
    """Main execution for model comparison"""
    print("FINAL MODEL COMPARISON: RF vs SVM vs XGBoost")
    print("=" * 60)
    
    # Load optimization results
    model_results = load_optimization_results()
    
    if not model_results:
        print("No optimization results found. Run individual model scripts first:")
        print("- python models/random_forest.py")
        print("- python models/svm.py")
        print("- python models/xgboost.py")
        return
    
    # Create comparison summary
    comparison_df = create_comparison_summary(model_results)
    
    # Create visualization plots
    create_performance_plots(comparison_df)
    
    # Analyze and rank results
    ranked_models = analyze_results(comparison_df)
    
    # Save final comparison results
    comparison_df.to_csv('../results/final_model_comparison.csv', index=False)
    ranked_models.to_csv('../results/final_model_ranking.csv', index=False)
    
    print(f"\n" + "=" * 60)
    print("COMPARISON COMPLETE")
    print("=" * 60)
    print("Results saved to:")
    print("- ../results/final_model_comparison.csv")
    print("- ../results/final_model_ranking.csv")
    print("- ../plots/final_model_comparison.png")

if __name__ == "__main__":
    main()