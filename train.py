import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import SpeechDataset, collate_fn, TextTransform
from model import SimpleMLP, CNNModel, RNNModel, TransformerModel
import os
import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Train STT Model')
    parser.add_argument('--model_type', type=str, default='bilstm', choices=['mlp', 'lstm', 'gru', 'bilstm', 'transformer'], help='Type of model')
    parser.add_argument('--epochs', type=int, default=25, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--output_dir', type=str, default='.', help='Directory to save checkpoints')
    parser.add_argument('--limit_samples', type=int, default=None, help='Limit dataset size (e.g. 500)')
    return parser.parse_args()

def greedy_decoder(output, text_transform):
    # output: (Time, Batch, n_class)
    # We take argmax
    arg_maxes = torch.argmax(output, dim=2) # (Time, Batch)
    decodes = []
    for i in range(arg_maxes.shape[1]):
        seq = arg_maxes[:, i]
        decoded_seq = []
        last_char = 0
        for idx in seq:
            if idx != 0 and idx != last_char:
                decoded_seq.append(idx.item())
            last_char = idx
        decodes.append(text_transform.int_to_text(decoded_seq))
        # Debug: print raw indices for the first item in batch
        if i == 0:
             print(f"Raw indices: {seq.tolist()}")
             print(f"Decoded indices: {decoded_seq}")
    return decodes

def main():
    args = parse_args()
    
    # Device configuration
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using MPS (macOS M-series) acceleration")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("Using CUDA acceleration")
    else:
        device = torch.device("cpu")
        print("Using CPU")

    # Hyperparameters
    batch_size = 16 # Small batch size for testing
    learning_rate = args.lr
    epochs = args.epochs
    
    # Create output dir if not exists
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Paths
    # Assuming the script is run from the parent directory or we use absolute paths
    # The user is in /Users/yanis/Documents/scia/parole/tp
    root_dir = "/LJSpeech-1.1"
    metadata_path = os.path.join(root_dir, "metadata.csv")
    
    # Check if dataset exists
    if not os.path.exists(root_dir):
        print(f"Dataset not found at {root_dir}")
        return

    # Dataset
    dataset = SpeechDataset(metadata_path, root_dir)
    
    # Use a subset if requested
    if args.limit_samples:
        print(f"Limiting dataset to {args.limit_samples} samples.")
        subset_indices = list(range(args.limit_samples))
        dataset = torch.utils.data.Subset(dataset, subset_indices)
    
    # Split into train and validation (e.g., 90% train, 10% val)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Model
    n_mels = 128
    # If dataset is a Subset, we need to access the underlying dataset for text_transform
    if isinstance(dataset, torch.utils.data.Subset):
        real_dataset = dataset.dataset
    else:
        real_dataset = dataset
        
    n_classes = len(real_dataset.text_transform.char_map) + 1 # +1 for blank
    
    # Configuration
    model_type = args.model_type
    
    if model_type == 'mlp':
        print("Training MLP Baseline...")
        # MLP expects flattened input (Batch, Time, n_mels) -> (Batch, Time, n_classes)
        # But SimpleMLP in model.py might expect (Batch, Time, Features)
        model = SimpleMLP(n_mels, n_classes)
    elif model_type == 'lstm':
        print("Training LSTM...")
        model = RNNModel(n_mels, n_classes, rnn_type='lstm', bidirectional=False)
    elif model_type == 'gru':
        print("Training GRU...")
        model = RNNModel(n_mels, n_classes, rnn_type='gru', bidirectional=False)
    elif model_type == 'bilstm':
        print("Training BiLSTM...")
        model = RNNModel(n_mels, n_classes, rnn_type='lstm', bidirectional=True)
    elif model_type == 'transformer':
        print("Training Transformer...")
        model = TransformerModel(n_mels, n_classes, d_model=256, nhead=4, num_layers=3)
    
    model = model.to(device)
    
    # Loss and Optimizer
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Scheduler (OneCycleLR is good for convergence)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, 
                                              steps_per_epoch=len(train_loader), 
                                              epochs=epochs)
    
    print("Starting training...")
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, (mfccs, labels, input_lengths, label_lengths) in enumerate(train_loader):
            # mfccs: (Batch, Time, n_mfcc)
            # labels: (Batch, Label_Len)
            
            mfccs = mfccs.to(device)
            labels = labels.to(device)
            # input_lengths and label_lengths usually stay on CPU for CTCLoss in some versions, 
            # but let's check. CTCLoss expects them as CPU tensors or on same device.
            # PyTorch CTCLoss handles CPU lengths fine.
            
            optimizer.zero_grad()
            
            outputs = model(mfccs) # (Batch, Time, n_classes)
            
            # CTCLoss expects (Time, Batch, n_classes)
            outputs = outputs.transpose(0, 1) 
            
            # Log Softmax
            outputs = nn.functional.log_softmax(outputs, dim=2)
            
            # CTCLoss on MPS is not fully supported/implemented in some versions.
            # Move to CPU for loss calculation
            loss = criterion(outputs.cpu(), labels.cpu(), input_lengths.cpu(), label_lengths.cpu())
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
        
        current_lr = scheduler.get_last_lr()[0]
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}, LR: {current_lr:.6f}")
        
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}")
        
        # Save checkpoint
        torch.save(model.state_dict(), os.path.join(args.output_dir, f"model_epoch_{epoch+1}.pth"))
        
        # Validation
        if (epoch + 1) % 1 == 0: # Validate every epoch
            print("Validation:")
            model.eval()
            with torch.no_grad():
                # Just take one batch from validation loader for visualization
                for mfccs, labels, input_lengths, label_lengths in val_loader:
                     mfccs = mfccs.to(device)
                     outputs = model(mfccs)
                     outputs = outputs.transpose(0, 1)
                     decodes = greedy_decoder(outputs, real_dataset.text_transform)
                     targets = [real_dataset.text_transform.int_to_text(l[:ll]) for l, ll in zip(labels, label_lengths)]
                     for i in range(min(3, len(decodes))):
                        print(f"Target: {targets[i]}")
                        print(f"Pred:   {decodes[i]}")
                        print("-" * 20)
                     break # Only one batch
            model.train()

if __name__ == "__main__":
    main()
