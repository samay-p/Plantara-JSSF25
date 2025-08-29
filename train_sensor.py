import pandas as pd
import os
import numpy as np
import torch
import joblib
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F  # for softmax
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, TensorDataset

# reproducibility
def set_seed(seed):
       np.random.seed(seed)          # NumPy
       torch.manual_seed(seed)       # PyTorch CPU
       torch.cuda.manual_seed(seed)  # PyTorch GPU
       torch.cuda.manual_seed_all(seed)  # PyTorch on all GPUs

set_seed(11)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data Loading and Preprocessing 
data = pd.read_csv('plant_health_data.csv')
input_features = data.drop(columns=['Timestamp', 'Plant_ID', 'Plant_Health_Status'])
labels = data['Plant_Health_Status']

# Encode labels: Healthy=0, Moderate Stress=1, High Stress=2
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(labels)

# Split into training and testing sets (80% train, 20% test), stratified by labels
X_train, X_test, y_train, y_test = train_test_split(
    input_features, labels, test_size=0.2, random_state=11, stratify=labels
)

# Scale the sensor features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# tensors and dataloaders
X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train, dtype=torch.long).to(device)
y_test_tensor = torch.tensor(y_test, dtype=torch.long).to(device)

batch_size = 32
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# define neural network
class SensorNN(nn.Module):
       def __init__(self, input_dim, num_classes):
              super(SensorNN, self).__init__()
              self.net = nn.Sequential(
              nn.Linear(input_dim, 128),
              nn.ReLU(),
              nn.BatchNorm1d(128),
              nn.Dropout(0.4),
              nn.Linear(128, 128),
              nn.ReLU(),
              nn.BatchNorm1d(128),
              nn.Dropout(0.4),
              nn.Linear(128, 64),
              nn.ReLU(),
              nn.BatchNorm1d(64),
              nn.Dropout(0.3),
              nn.Linear(64, num_classes)  
       )
    
       def forward(self, x):
              return self.net(x)

input_dim = X_train_tensor.shape[1]
num_classes = len(label_encoder.classes_)
model = SensorNN(input_dim, num_classes).to(device)

# loss, optim, scheduler
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# train neural network
epochs = 300
for epoch in range(epochs):
       model.train()
       total_loss = 0
       correct = 0
       total_samples = 0

       for X_batch, y_batch in train_loader:
              X_batch, y_batch = X_batch.to(device), y_batch.to(device)
              optimizer.zero_grad()
              outputs = model(X_batch)
              loss = criterion(outputs, y_batch)
              loss.backward()
              optimizer.step()

              total_loss += loss.item()
              predicted = torch.argmax(outputs, dim=1)
              correct += (predicted == y_batch).sum().item()
              total_samples += y_batch.size(0)
    
       train_loss = total_loss / len(train_loader)
       train_accuracy = correct / total_samples

       print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Train Accuracy: {train_accuracy:.4f}")

# evaluate neural network
model.eval()
nn_probs = []  # list to store probabilities from NN for each test batch
with torch.no_grad():
       for X_batch, _ in test_loader:
              X_batch = X_batch.to(device)
              outputs = model(X_batch)
              probs = F.softmax(outputs, dim=1)  # convert logits to probabilities
              nn_probs.append(probs.cpu().numpy())
nn_probs = np.concatenate(nn_probs, axis=0)  # shape: (num_test_samples, num_classes)


# train random forest classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=11)
rf_model.fit(X_train, y_train)
rf_probs = rf_model.predict_proba(X_test)  # shape: (num_test_samples, num_classes)

# Print Feature Importances from Random Forest
print("\nFeature Importances (Random Forest):")
for feature, importance in zip(input_features.columns, rf_model.feature_importances_):
       print(f"{feature}: {importance:.4f}")

rf_weight = 0.75
nn_weight = 0.25

# ensemble predictions
ensemble_probs = rf_weight * rf_probs + nn_weight * nn_probs
ensemble_preds = np.argmax(ensemble_probs, axis=1)

# evaluate ensemble model
ensemble_accuracy = accuracy_score(y_test, ensemble_preds)
print(f"\nEnsemble Test Accuracy: {ensemble_accuracy:.4f}")

# Neural Network accuracy on test set
nn_preds = np.argmax(nn_probs, axis=1)
nn_accuracy = accuracy_score(y_test, nn_preds)
print(f"Neural Network Test Accuracy: {nn_accuracy:.4f}")

# Random Forest accuracy on test set
rf_preds = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_preds)
print(f"Random Forest Test Accuracy: {rf_accuracy:.4f}")

# saving models
save_dir = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\saved_models'
# Create the directory
os.makedirs(save_dir, exist_ok=True)

# Saving custom neural network
nn_weights_path = os.path.join(save_dir, 'custom_sensor.pth')
torch.save(model.state_dict(), nn_weights_path)

# Saving random forest model
rf_model_path = os.path.join(save_dir, 'random_forest_sensor.pkl')
joblib.dump(rf_model, rf_model_path)
