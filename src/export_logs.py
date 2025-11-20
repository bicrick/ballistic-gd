import os
import json
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

def export_logs_to_json(log_dir='runs', output_file='dashboard/data.json'):
    """
    Parses TensorBoard logs and exports them to a JSON file for the dashboard.
    """
    if not os.path.exists(log_dir):
        print(f"Log directory {log_dir} not found.")
        return

    experiments_data = {}

    # Iterate through experiment folders in runs/
    for experiment_name in os.listdir(log_dir):
        exp_path = os.path.join(log_dir, experiment_name)
        
        if not os.path.isdir(exp_path):
            continue
            
        print(f"Processing experiment: {experiment_name}")
        
        # Initialize EventAccumulator to read the logs
        event_acc = EventAccumulator(exp_path)
        event_acc.Reload()

        # Extract scalar tags we care about
        # We defined these in src/train.py:
        # 'Training/Loss_Epoch', 'Training/Accuracy_Epoch', 
        # 'Validation/Loss', 'Validation/Accuracy', 'Performance/Time_Elapsed'
        
        tags = event_acc.Tags()['scalars']
        
        exp_data = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'time': []
        }
        
        # Helper to extract steps and values
        def extract_series(tag):
            if tag in tags:
                return [{'step': s.step, 'value': s.value} for s in event_acc.Scalars(tag)]
            return []

        exp_data['train_loss'] = extract_series('Training/Loss_Epoch')
        exp_data['train_acc'] = extract_series('Training/Accuracy_Epoch')
        exp_data['val_loss'] = extract_series('Validation/Loss')
        exp_data['val_acc'] = extract_series('Validation/Accuracy')
        exp_data['time'] = extract_series('Performance/Time_Elapsed')
        
        experiments_data[experiment_name] = exp_data

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(experiments_data, f, indent=2)
        
    print(f"\nSuccessfully exported data to {output_file}")

if __name__ == "__main__":
    export_logs_to_json()

