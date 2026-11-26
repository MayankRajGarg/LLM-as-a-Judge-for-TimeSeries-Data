import json
import os

# The 10 dataset files from your directory
target_files = [
    "linear_spike_dataset.json",
    "mean_shift_query_dataset.json",
    "multi_metric_consistency_dataset.json",
    "relative_extremum_dataset.json",
    "seasonal_drop_dataset.json",
    "shape_classification_dataset.json",
    "structural_break_dataset.json",
    "temporal_ordering_dataset.json",
    "trend_comparison_dataset.json",
    "volatility_shift_dataset.json"
]

output_filename = "sample_real_data.jsonl"
file_counts = {}
total_written = 0

TOP_N = 20  # Limit per dataset file

with open(output_filename, 'w', encoding='utf-8') as out_f:
    for filename in target_files:
        if os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                    
                    # Extract top N instances
                    if isinstance(data, list):
                        top_instances = data[:TOP_N]
                    else:
                        top_instances = [data]
                    
                    # Write each instance as a single JSON line
                    for instance in top_instances:
                        out_f.write(json.dumps(instance) + '\n')
                        
                    file_counts[filename] = len(top_instances)
                    total_written += len(top_instances)
                    
                except json.JSONDecodeError as e:
                    print(f"Error decoding {filename}: {e}")
        else:
            print(f"Warning: File {filename} not found.")

# Print Summary Diagnostics
print("\n" + "=" * 50)
print(f"EXPORT COMPLETE: {output_filename} (JSONL Format)")
print("=" * 50)
for fn, count in file_counts.items():
    print(f"  - {fn}: {count} samples written")
print("-" * 50)
print(f"Total Lines/Instances in '{output_filename}': {total_written}")