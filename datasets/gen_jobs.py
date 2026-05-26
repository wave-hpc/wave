import numpy as np
import pandas as pd


#WAVE

def generate_jobs(n_jobs, mode, cluster_nodes=None):
    if mode == 'normal':
        cpi = np.random.normal(loc=5, scale=1.8, size=n_jobs)
        cpi = np.clip(cpi, 1.0, 10)
    else:
        cpi = 5 + np.random.standard_cauchy(size=n_jobs) * 0.5 
        cpi = np.clip(cpi, 1.0, 10)

    min_instructions = 1e6
    max_instructions = 1e13
    # had to use log because of the difference in scale
    log_min = np.log10(min_instructions) #FIXME: use different distributions here?
    log_max = np.log10(max_instructions)
    
    log_instructions = np.random.uniform(log_min, log_max, n_jobs)
    num_instructions = 10 ** log_instructions
    
    if cluster_nodes is not None and cluster_nodes > 9:
        max_nodes = int(cluster_nodes * 0.2) # Max job takes up to 20% of cluster
        max_nodes = max(max_nodes, 9)
        
        log_node_min = np.log10(1)
        log_node_max = np.log10(max_nodes)
        log_nodes = np.random.uniform(log_node_min, log_node_max, n_jobs)
        num_nodes = np.clip(10 ** log_nodes, 1, max_nodes).astype(int)
    else:
        num_nodes = np.random.choice([1,2,3,4,5,6,7,8,9], size=n_jobs, p=[0.25, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05])
    
    #Memory in GB (0.1 to 100 GB)
    log_mem_min = np.log10(0.1)
    log_mem_max = np.log10(100.0)
    memory_gb = 10 ** np.random.uniform(log_mem_min, log_mem_max, n_jobs)
    
    #Priority (1=Low, 2=Normal, 3=High)
    priority = np.random.choice([1, 2, 3], size=n_jobs, p=[0.2, 0.6, 0.2])
    
    df = pd.DataFrame({
        'job_id': range(n_jobs),  
        'CPI': cpi,
        '#I': num_instructions,
        '#nodes': num_nodes,
        'Memory_GB': np.round(memory_gb, 2),
        'Priority': priority
    })
    
    return df

import os
import sys
import json

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)
supercomputers_file = os.path.join(parent_dir, "supercomputers.json")

def main():
    if not os.path.exists(supercomputers_file):
        print(f"Error: {supercomputers_file} not found.")
        sys.exit(1)

    with open(supercomputers_file, "r", encoding="utf-8") as f:
        sc_data = json.load(f)

    print("=== Supercomputer Job Generator ===")
    print("Select a supercomputer to generate jobs for:")
    
    systems = list(sc_data.keys())
    for i, sys_name in enumerate(systems):
        print(f"  {i + 1}. {sys_name}")
        
    while True:
        try:
            choice = input(f"Enter your choice (1-{len(systems)}): ")
            idx = int(choice) - 1
            if 0 <= idx < len(systems):
                selected_system = systems[idx]
                break
            else:
                print("Invalid number.")
        except ValueError:
            print("Please enter a valid integer.")

    while True:
        try:
            min_input = input("Enter minimum jobs for the smallest cluster (default 200): ")
            min_jobs = int(min_input) if min_input.strip() else 200
            
            max_input = input("Enter maximum jobs for the largest cluster (default 1000): ")
            max_jobs = int(max_input) if max_input.strip() else 1000
            
            if min_jobs > 0 and max_jobs >= min_jobs:
                break
            else:
                print("Values must be positive and max >= min.")
        except ValueError:
            print("Please enter valid integers.")

    print(f"\nGenerating between {min_jobs} and {max_jobs} jobs for '{selected_system}' clusters...")
    clusters = sc_data[selected_system]
    
    min_nodes = min(clusters.values()) if clusters else 0
    max_nodes = max(clusters.values()) if clusters else 0
    node_range = max_nodes - min_nodes
    
    for ctype, num_nodes in clusters.items():
        if node_range == 0:
            n_jobs_target = max_jobs
        else:
            fraction = (num_nodes - min_nodes) / node_range
            n_jobs_target = int(min_jobs + fraction * (max_jobs - min_jobs))
            
        # We use 'normal' mode for regular simulation and scale node requests
        print(f"  -> [{ctype}]: {num_nodes} nodes -> Generating {n_jobs_target} dataset...")
        df_jobs = generate_jobs(n_jobs_target, mode='normal', cluster_nodes=num_nodes)
        
        out_filename = f"jobs_{selected_system}_{ctype}.csv"
        out_path = os.path.join(parent_dir, out_filename)
        df_jobs.to_csv(out_path, index=False)
        print(f"     Saved to datasets/{out_filename}")
        
    print("\n✅ Job generation complete!")

if __name__ == "__main__":
    main()
