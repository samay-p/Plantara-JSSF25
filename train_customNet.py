# imports
import os
import torch
import numpy as np
import random
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from Tomato_CNN import ConvNeuralNet # import cnn from other file
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
from collections import Counter

# reproducibility
def set_seed(seed):
    random.seed(seed) # random
    np.random.seed(seed) # numpy
    torch.manual_seed(seed) # pytorch cpu
    torch.cuda.manual_seed(seed) # pytorch gpu
    torch.cuda.manual_seed_all(seed) # pytorch all gpus

set_seed(11)
num_epochs = 20
base_lr = 0.001

# checking for device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# transforms/preprocessing for data
train_transforms = transforms.Compose([
    transforms.Resize((256, 256)), 
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.RandomRotation(degrees=60),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),  # Simulates different lighting conditions
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),  # Small translations and scaling variations
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  # Blurs the image slightly to simulate focus changes
    transforms.RandomPerspective(distortion_scale=0.2, p=0.2),  # Mimics minor perspective shifts
    transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
    transforms.ToTensor()  
])

test_val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# data path
dataset_path = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\final_mask_dataset_tomato'
full_dataset = ImageFolder(root=dataset_path, transform=test_val_transforms)

# Stratified split of dataset into train, val, and test
# ratios: 75%, 12.5%, 12.5%
train_idx, temp_idx = train_test_split(range(len(full_dataset)), test_size=0.25, stratify=[label for _, label in full_dataset.imgs]) # only need label
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=[full_dataset.imgs[i][1] for i in temp_idx]) # Further split the temp set into validation and test 

# Create subsets for train, validation, and test sets
train_dataset = Subset(full_dataset, train_idx)
val_dataset = Subset(full_dataset, val_idx)
test_dataset = Subset(full_dataset, test_idx) # not used here. Done to prevent data leakage.

# Apply transforms separately after the split
train_dataset.transform = train_transforms   

# Count occurrences of each class
label_counts_dict = Counter(full_dataset.targets)

# Ensure class counts are in correct order (sorted by class index)
label_counts = [label_counts_dict[i] for i in sorted(label_counts_dict.keys())]

# Compute class weights (higher for underrepresented classes. inverse frequency)
class_weights = []
for count in label_counts:
    class_weights.append(1.0 / count)
    
# Assign sample weights based on class labels
sample_weights = []
for label in full_dataset.targets:
    sample_weights.append(class_weights[label])

# for use with criterion later
class_weights = torch.tensor(class_weights).float().to(device)

# Assign sample weights specifically to train_loader to avoid index out of range errors
train_sample_weights = [sample_weights[i] for i in train_idx]
my_sampler = WeightedRandomSampler(train_sample_weights, num_samples=len(sample_weights), replacement=True)

# Create DataLoaders for each dataset with the sampler applied to the train set
train_loader = DataLoader(train_dataset, batch_size=32, sampler=my_sampler, drop_last=True) # dropping last batch if incomplete to avoid list index out of range errors
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, drop_last=True) # fix this to not drop last batch in future...
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, drop_last=True ) # once again not used, since this is only train/val

# define model
custom_model = ConvNeuralNet(num_classes=9).to(device)

criterion = nn.CrossEntropyLoss(reduction='mean', weight=class_weights) # softmax fx is internalized... since expects raw logits from CNNN
optimizer = torch.optim.AdamW(custom_model.parameters(), lr=base_lr)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3) # auto reduces lr if val loss stop decreasing

# define training
def train_one_epoch(custom_model, train_loader, optimizer, criterion):
    custom_model.train()
    total_loss = 0
    total = 0
    correct = 0
    for images, labels in train_loader:
        # send to gpu
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        output_custom = custom_model(images)
        
        train_loss = criterion(output_custom, labels)
        train_loss.backward()
        optimizer.step()
        
        total_loss += train_loss.item() # accumulate loss
        predictions = torch.max(output_custom, 1)[1] # find "class" with highest value... first index is just the actual max
        correct += (predictions== labels).sum().item() # sum number of correct predictions by checking element wise in labels arrays and pred arrays
        total += labels.size(0)  # accumulate total samples 
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    print(f'Training Accuracy: {accuracy}, Average Loss: {avg_loss}')

    return accuracy, avg_loss

# define validation
def val_one_epoch(custom_model, val_loader, criterion):
    custom_model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            output_custom = custom_model(images)
            
            
            val_loss = criterion(output_custom, labels)
            
            total_loss += val_loss.item()
            
            predictions = torch.max(output_custom, 1)[1] # find "class" with highest value... first index is just the actual max
            correct += (predictions== labels).sum().item() # sum number of correct predictions by checking element wise in labels arrays and pred arrays
            total += labels.size(0) # accumulate total samples 
    
    accuracy = correct / total
    avg_loss = total_loss / len(val_loader)
    print(f'Validation Accuracy: {accuracy}, Average Loss: {avg_loss}')
    scheduler.step(avg_loss)
    
    return accuracy, avg_loss # used for implementation of early stopping
        
# early stopping implementation
best_val_accuracy = 0.0
epochs_without_improvement = 0
patience = 6  # Number of epochs to wait for improvement

# Directory for saving models
save_dir = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\model_weights'
os.makedirs(save_dir, exist_ok=True)

# loop epochs

# Define warm-up parameters
warmup_epochs = 5  # Number of warm-up epochs
warmup_start_lr = 5e-7  # Starting LR for warm-up

# Compute warm-up LRs per epoch
warmup_lrs = np.linspace(warmup_start_lr, 0.0001, warmup_epochs)

# Lists to store training and validation metrics
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}:")
    
    # Apply warm-up LR for the first `warmup_epochs`
    if epoch < warmup_epochs:
        new_lr = warmup_lrs[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr
        print(f"Warm-up LR: {new_lr:.6f}")
        
    train_accuracy, train_loss = train_one_epoch(custom_model, train_loader, optimizer, criterion)
    val_accuracy, val_loss = val_one_epoch(custom_model, val_loader, criterion)

    # Store metrics for plotting
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)
    
    # Early Stopping Logic
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    # Check if the training should stop early
    if epochs_without_improvement >= patience:
       print(f"Early stopping triggered. No improvement in validation accuracy for {patience} epochs.")
        
       # Save the model after early stopping is triggered (no improvement for 'patience' epochs)
       checkpoint_path = os.path.join(save_dir, 'custom_model.pth')  
       torch.save(custom_model.state_dict(), checkpoint_path)
       print("Model saved after early stopping!")
        
       break  # Stop the training loop early

# Save the model after all epochs complete (if early stopping is not triggered)
if epochs_without_improvement < patience:
    checkpoint_path = os.path.join(save_dir, 'custom_model.pth')
    torch.save(custom_model.state_dict(), checkpoint_path)
    print("Model saved after all epochs completed!")
    
# Plot Accuracy
plt.figure(figsize=(10, 5))
plt.plot(train_accuracies, label="Training Accuracy", marker='x')
plt.plot(val_accuracies, label="Validation Accuracy", marker='x')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs. Validation Accuracy")
plt.legend()
plt.grid()
plt.show()

# Plot Loss
plt.figure(figsize=(10, 5))
plt.plot(train_losses, label="Training Loss", marker='x')
plt.plot(val_losses, label="Validation Loss", marker='x')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs. Validation Loss")
plt.legend()
plt.grid()
plt.show()
