import torch
import torch.nn as nn
import time
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

def train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, writer, 
                    collision_data=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Check if optimizer needs collision closure (for ballistic optimizer)
    needs_collision_closure = hasattr(optimizer, 'requires_collision_closure') and \
                              optimizer.requires_collision_closure
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}", unit="batch")
    
    for batch_idx, (data, target) in enumerate(pbar):
        data, target = data.to(device), target.to(device)
        
        # Capture output for metrics
        output_holder = {}
        
        # Ground closure: uses mini-batch for efficient gradient updates
        def ground_closure():
            optimizer.zero_grad()
            out = model(data)
            loss = criterion(out, target)
            loss.backward()
            
            # Capture the first forward pass output for metrics
            if 'out' not in output_holder:
                output_holder['out'] = out.detach()
                
            return loss
        
        # Collision closure: uses subset for collision detection
        collision_closure = None
        if needs_collision_closure and collision_data is not None:
            collision_data_batch, collision_target = collision_data
            collision_data_batch = collision_data_batch.to(device)
            collision_target = collision_target.to(device)
            
            def collision_closure():
                # No gradient computation needed for collision detection
                with torch.no_grad():
                    out = model(collision_data_batch)
                    loss = criterion(out, collision_target)
                return loss
        
        # Update weights
        if needs_collision_closure:
            loss = optimizer.step(ground_closure, collision_closure)
        else:
            loss = optimizer.step(ground_closure)
        
        # Ensure we always have metrics by evaluating on mini-batch if not captured
        if 'out' not in output_holder:
            with torch.no_grad():
                output = model(data)
                output_holder['out'] = output
        
        # Retrieve captured output
        output = output_holder['out']
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(output.data, 1)
        total += target.size(0)
        correct += (predicted == target).sum().item()
        
        # Log step-level metrics
        global_step = epoch * len(train_loader) + batch_idx
        if batch_idx % 10 == 0:
            writer.add_scalar('Training/Loss_Step', loss.item(), global_step)
            
            # Log gradient norms (useful for physics/ballistics debugging)
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            writer.add_scalar('Debug/Gradient_Norm', total_norm, global_step)
            
        pbar.set_postfix({'loss': loss.item()})
        
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def evaluate(model, test_loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            
            output = model(data)
            loss = criterion(output, target)
            
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
    avg_loss = running_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy

def train_experiment(experiment_name, model, optimizer, train_loader, test_loader, epochs=5, 
                     device='cpu', collision_data=None, early_stop_acc=99.95, hparams=None):
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(f'runs/{experiment_name}/{timestamp}')
    criterion = nn.CrossEntropyLoss()
    
    print(f"\nStarting experiment: {experiment_name}")
    print(f"Device: {device}")
    print(f"Early stopping enabled: will stop if train accuracy >= {early_stop_acc:.2f}%")
    
    # Log hyperparameters as text
    if hparams is not None:
        hparam_text = "\n".join([f"{k}: {v}" for k, v in hparams.items()])
        writer.add_text('Hyperparameters', hparam_text, 0)
        print(f"\nHyperparameters:")
        print(hparam_text)
    
    model.to(device)
    
    start_time = time.time()
    
    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, 
                                               device, epoch, writer, collision_data)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        # Log epoch-level metrics
        writer.add_scalar('Training/Loss_Epoch', train_loss, epoch)
        writer.add_scalar('Training/Accuracy_Epoch', train_acc, epoch)
        writer.add_scalar('Validation/Loss', test_loss, epoch)
        writer.add_scalar('Validation/Accuracy', test_acc, epoch)
        writer.add_scalar('Performance/Time_Elapsed', time.time() - start_time, epoch)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.2f}% - Test Acc: {test_acc:.2f}%")
        
        # Early stopping check
        if train_acc >= early_stop_acc:
            elapsed_time = time.time() - start_time
            print(f"\n{'='*60}")
            print(f"EARLY STOPPING: Training accuracy reached {train_acc:.2f}%")
            print(f"Stopped at epoch {epoch+1}/{epochs}")
            print(f"Total training time: {elapsed_time:.2f} seconds")
            print(f"Final test accuracy: {test_acc:.2f}%")
            print(f"{'='*60}\n")
            break
    
    # Log final metrics with hyperparameters for TensorBoard hparams dashboard
    if hparams is not None:
        writer.add_hparams(
            hparams,
            {
                'hparam/final_train_acc': train_acc,
                'hparam/final_test_acc': test_acc,
                'hparam/final_train_loss': train_loss,
                'hparam/final_test_loss': test_loss,
                'hparam/epochs_completed': epoch + 1,
                'hparam/total_time_sec': time.time() - start_time
            }
        )
    
    writer.close()
    
    total_time = time.time() - start_time
    print(f"Experiment {experiment_name} completed in {total_time:.2f} seconds.")
