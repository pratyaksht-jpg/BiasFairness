"""
Comprehensive experiment comparing CEbUTAI against MEDFAIR baselines
Following the experimental design outlined in your requirements
"""

import subprocess
import pandas as pd

# Datasets for comparison
datasets = ['HAM10000']  # Start with HAM10000 as specified
sensitive_attrs = ['Sex', 'Age']  # As available in dataset

# Model selection strategies
selection_strategies = ['overall_auc', 'DTO', 'pareto']

# Methods to compare against
methods = ['baseline', 'CEbUTAI', 'resampling', 'LAFTR', 'GroupDRO', 'SWAD', 'SAM']

def run_experiment(dataset, sensitive_attr, method, selection_strategy):
    """Run single experiment configuration"""
    cmd = [
        'python', 'main.py',
        '--experiment', method,
        '--dataset_name', dataset,
        '--sensitive_name', sensitive_attr,
        '--total_epochs', '20',
        '--batch_size', '32',
        '--model_selection', selection_strategy,
        '--sens_classes', '2',
        '--output_dim', '1' if dataset == 'HAM10000' else '2'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result

def main():
    results = []
    
    for dataset in datasets:
        for sensitive_attr in sensitive_attrs:
            for selection_strategy in selection_strategies:
                for method in methods:
                    print(f"Running: {method} on {dataset}-{sensitive_attr} with {selection_strategy}")
                    
                    result = run_experiment(dataset, sensitive_attr, method, selection_strategy)
                    
                    if result.returncode == 0:
                        print(f"✅ Success: {method}")
                    else:
                        print(f"❌ Failed: {method} - {result.stderr}")
                    
                    results.append({
                        'dataset': dataset,
                        'sensitive_attr': sensitive_attr,
                        'method': method,
                        'selection_strategy': selection_strategy,
                        'success': result.returncode == 0,
                        'output': result.stdout if result.returncode == 0 else result.stderr
                    })
    
    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv('cebutai_experiment_results.csv', index=False)

if __name__ == '__main__':
    main()