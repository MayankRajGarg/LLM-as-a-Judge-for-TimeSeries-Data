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

output_filename = "real_data.jsonl"
file_counts = {}
total_written = 0

with open(output_filename, 'w', encoding='utf-8') as out_f:
    for filename in target_files:
        if os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                try:
                    data = json.load(f)
                    
                    # Process ALL instances in the file
                    if isinstance(data, list):
                        all_instances = data
                    else:
                        all_instances = [data]
                    
                    # Clean metadata & write each instance as a single JSON line
                    for instance in all_instances:
                        # Remove original_global_index if present in meta
                        if "meta" in instance and "original_global_index" in instance["meta"]:
                            del instance["meta"]["original_global_index"]
                            
                        out_f.write(json.dumps(instance) + '\n')
                        
                    file_counts[filename] = len(all_instances)
                    total_written += len(all_instances)
                    
                except json.JSONDecodeError as e:
                    print(f"Error decoding {filename}: {e}")
        else:
            print(f"Warning: File {filename} not found.")

# Summary Diagnostics
print("\n" + "=" * 50)
print(f"EXPORT COMPLETE: {output_filename} (All Instances JSONL)")
print("=" * 50)
for fn, count in file_counts.items():
    print(f"  - {fn}: {count} samples written")
print("-" * 50)
print(f"Total Lines/Instances in '{output_filename}': {total_written}")