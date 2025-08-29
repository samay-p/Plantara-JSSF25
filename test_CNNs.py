# imports
import os
import torch
import numpy as np
import random
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
from sklearn.model_selection import train_test_split
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import transforms
from Tomato_CNN import ConvNeuralNet # import cnn from other file
from collections import Counter

# reproducibility
def set_seed(seed):
    random.seed(seed) # random
    np.random.seed(seed) # numpy
    torch.manual_seed(seed) # pytorch cpu
    torch.cuda.manual_seed(seed) # pytorch gpu
    torch.cuda.manual_seed_all(seed) # pytorch all gpus

set_seed(11)
num_epochs = 10

# checking for device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

test_val_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

# data path
dataset_path = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\final_mask_dataset_tomato'
full_dataset = ImageFolder(root=dataset_path, transform=test_val_transforms)

# Stratified split of dataset into train, val, and test
# ratios: 75%, 12.5%, 12.5%
# train and val not used here obviously
train_idx, temp_idx = train_test_split(range(len(full_dataset)), test_size=0.25, stratify=[label for _, label in full_dataset.imgs]) # _ is to ignore first element(path) only need label
val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, stratify=[full_dataset.imgs[i][1] for i in temp_idx]) # Further split the temp set into validation and test 

# Create subsets for train, validation, and test sets
train_dataset = Subset(full_dataset, train_idx) # not used
val_dataset = Subset(full_dataset, val_idx) # not used
test_dataset = Subset(full_dataset, test_idx)

# Create DataLoaders for each dataset with the sampler applied to the train set
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, drop_last=True )

# Load Custom Model and its weights
custom_model = ConvNeuralNet(num_classes=9).to(device)
custom_model_path = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\model_weights\custom_model.pth'
custom_model.load_state_dict(torch.load(custom_model_path, map_location=device))
custom_model.eval()

# Load EfficientNet Model and its weights
efficient_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
num_ftrs = efficient_model.classifier[1].in_features
efficient_model.classifier[1] = nn.Linear(num_ftrs, 9)
efficient_model = efficient_model.to(device)
efficient_model_path = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\model_weights\efficientnet_model.pth'
efficient_model.load_state_dict(torch.load(efficient_model_path, map_location=device))
efficient_model.eval()

# Count occurrences of each class
label_counts_dict = Counter(full_dataset.targets)

# Ensure class counts are in correct order (sorted by class index)
label_counts = [label_counts_dict[i] for i in sorted(label_counts_dict.keys())]

# Compute class weights (higher for underrepresented classes. inverse frequency)
class_weights = []
for count in label_counts:
    class_weights.append(1.0 / count)

# for use with criterion later
class_weights = torch.tensor(class_weights).float().to(device)

criterion = nn.CrossEntropyLoss(reduction='mean', weight=class_weights)

# Ensemble prediction function: Average the softmax outputs
def ensemble_predict(models, images, weights):
    with torch.no_grad():
       outputs = [F.softmax(model(images), dim=1) for model in models]
        
       weights = torch.tensor(weights, device=images.device, dtype=torch.float32)
       weights /= weights.sum()  # Normalize to sum to 1

        # Compute weighted average
       weighted_output = torch.stack(outputs) * weights[:, None, None]
       avg_output = weighted_output.sum(dim=0)

    return avg_output

# Testing function to compute overall accuracy
def test_ensemble(custom_model, efficient_model, test_loader, criterion, weights, num_classes=9):
    models_list = [custom_model, efficient_model]
    total_loss = 0.0
    correct = 0
    total = 0
    
    # For per-class metrics
    class_correct = torch.zeros(num_classes).to(device)
    class_total = torch.zeros(num_classes).to(device)
    class_fp = torch.zeros(num_classes).to(device)  # Track false positives
    
    custom_model.eval()
    efficient_model.eval()
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            # Ensemble prediction
            avg_output = ensemble_predict(models_list, images, weights)
            
            loss = criterion(avg_output, labels)
            total_loss += loss.item()
            
            _, predicted = torch.max(avg_output, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)
            
            # Update metrics for each class
            for i in range(labels.size(0)):
                label = labels[i]
                pred = predicted[i]
                class_total[label] += 1
                if pred == label:
                    class_correct[label] += 1
                else:
                    class_fp[pred] += 1  # Count false positives
    
    accuracy = correct / total
    avg_loss = total_loss / len(test_loader)
    print(f"Ensemble Test Accuracy: {accuracy:.4f}, Average Loss: {avg_loss:.4f}")
    for i in range(num_classes):
        if class_total[i] > 0:
            print(f"Class {i}: {class_correct[i]/class_total[i]:.4f} ({int(class_correct[i])}/{int(class_total[i])})")

    # Calculate macro-averaged metrics
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0
    
    for c in range(num_classes):
        tp = class_correct[c].item()
        fp = class_fp[c].item()
        total_real = class_total[c].item()
        fn = total_real - tp if total_real else 0

        # Calculate precision
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Calculate recall (same as class accuracy)
        recall = tp / total_real if total_real > 0 else 0.0
        
        # Calculate F1 score
        if (precision + recall) > 0:
            f1 = 2 * (precision * recall) / (precision + recall)
        else:
            f1 = 0.0
        
        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1

    macro_precision /= num_classes
    macro_recall /= num_classes
    macro_f1 /= num_classes
    
    print(f"Macro Precision: {macro_precision:.4f}, Macro Recall: {macro_recall:.4f}, Macro F1: {macro_f1:.4f}")

# Run ensemble testing
weights = [10, 9] # more reliant on custom model
print("\nFinal Test Results:")
test_ensemble(custom_model, efficient_model, test_loader, criterion, weights)
