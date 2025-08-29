# imports
import os
import torch
import numpy as np
import random
import torch.nn as nn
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
test_dataset = Subset(full_dataset, test_idx)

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
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, drop_last=True )

# define models
custom_model = ConvNeuralNet(num_classes=9).to(device)
pre_trained_model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
num_ftrs = pre_trained_model.classifier[1].in_features  # Get input features of the last FC layer
pre_trained_model.classifier[1] = nn.Linear(num_ftrs, 9)  
pre_trained_model = pre_trained_model.to(device)

criterion = nn.CrossEntropyLoss(reduction='mean', weight=class_weights) # softmax fx is internalized... since expects raw logits from CNNN
optimizer = torch.optim.Adam(list(custom_model.parameters()) + list(pre_trained_model.parameters()), lr=0.001)
scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3) # auto reduces lr if val loss stop decreasing

# define training
def train_one_epoch(custom_model, pre_trained_model, train_loader, optimizer, criterion):
    custom_model.train()
    pre_trained_model.train()
    total_loss = 0
    total = 0
    correct = 0
    for images, labels in train_loader:
        # send to gpu
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        output_custom = custom_model(images)
        output_pre_trained = pre_trained_model(images)
        
        # Ensemble: Averaging outputs
        combined_output = (output_custom + output_pre_trained) / 2
        
        train_loss = criterion(combined_output, labels)
        train_loss.backward()
        optimizer.step()
        
        total_loss += train_loss.item() # accumulate loss
        predictions = torch.max(combined_output, 1)[1] # find "class" with highest value... first index is just the actual max
        correct += (predictions== labels).sum().item() # sum number of correct predictions by checking element wise in labels arrays and pred arrays
        total += labels.size(0)  # accumulate total samples 
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    print(f'Training Accuracy: {accuracy}, Average Loss: {avg_loss}')

# define validation
def val_one_epoch(custom_model, pre_trained_model, val_loader, criterion):
    custom_model.eval()
    pre_trained_model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            output_custom = custom_model(images)
            output_pre_trained = pre_trained_model(images)
            
            # Ensemble: Averaging outputs
            combined_output = (output_custom + output_pre_trained) / 2
            
            val_loss = criterion(combined_output, labels)
            
            total_loss += val_loss.item()
            
            predictions = torch.max(combined_output, 1)[1] # find "class" with highest value... first index is just the actual max
            correct += (predictions== labels).sum().item() # sum number of correct predictions by checking element wise in labels arrays and pred arrays
            total += labels.size(0) # accumulate total samples 
    
    accuracy = correct / total
    avg_loss = total_loss / len(val_loader)
    print(f'Validation Accuracy: {accuracy}, Average Loss: {avg_loss}')
    scheduler.step(avg_loss)
    
# define testing
def testing(custom_model, pre_trained_model, test_loader, criterion, num_classes=9):
    custom_model.eval()
    pre_trained_model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    class_correct = torch.zeros(num_classes).to(device)
    class_total = torch.zeros(num_classes).to(device)
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            output_custom = custom_model(images)
            output_pre_trained = pre_trained_model(images)

            # Ensemble: Averaging outputs
            combined_output = (output_custom + output_pre_trained) / 2
            
            test_loss = criterion(combined_output, labels)
            total_loss += test_loss.item()
            
            predictions = torch.max(combined_output, 1)[1]
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            
            for i in range(labels.size(0)):
                label = labels[i]
                class_total[label] += 1
                if predictions[i] == label:
                    class_correct[label] += 1

    
    accuracy = correct / total
    avg_loss = total_loss / len(test_loader)
    print(f'Test Accuracy: {accuracy}, Average Loss: {avg_loss}')
    for i in range(num_classes):
        if class_total[i] > 0:
            acc = class_correct[i] / class_total[i]
            print(f"Class {i}: {acc:.4f} ({int(class_correct[i])}/{int(class_total[i])})")
        
for epoch in range(num_epochs):
    print(f"\nEpoch {epoch+1}:")
    train_one_epoch(custom_model, pre_trained_model, train_loader, optimizer, criterion)
    val_one_epoch(custom_model, pre_trained_model, val_loader, criterion)

# Final testing
print("\nFinal Test Results:")
testing(custom_model, pre_trained_model, test_loader, criterion)
