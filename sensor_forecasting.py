import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

# Load dataset
df = pd.read_csv("plant_health_data.csv")

# Convert Timestamp to datetime and sort by Plant_ID and Timestamp
df['Timestamp'] = pd.to_datetime(df['Timestamp'])
df = df.sort_values(by=['Plant_ID', 'Timestamp'])

# List of features to normalize (excluding 'Timestamp' and 'Plant_ID')
features = ['Soil_Moisture', 'Ambient_Temperature', 'Soil_Temperature', 
            'Humidity', 'Light_Intensity', 'Soil_pH', 'Nitrogen_Level', 
            'Phosphorus_Level', 'Potassium_Level', 'Chlorophyll_Content', 
            'Electrochemical_Signal']

# Function to cap outliers using the specified lower and upper percentiles
def cap_outliers(df, features, lower_percentile=15, upper_percentile=85):
       for feature in features:
              lower_limit = np.percentile(df[feature], lower_percentile)
              upper_limit = np.percentile(df[feature], upper_percentile)
              df[feature] = np.clip(df[feature], lower_limit, upper_limit)  # Cap values
       return df

# Apply capping to the features
df = cap_outliers(df, features)

# Normalize only the features using MinMaxScaler
scaler = MinMaxScaler()
df[features] = scaler.fit_transform(df[features])

# Prepare the dataset for time-series forecasting
def create_sequences_by_plant(data, seq_length):
       sequences = []
       labels = []
    
       # Get unique plant IDs
       plant_ids = data['Plant_ID'].unique()
    
       # Create sequences for each plant separately
       for plant_id in plant_ids:
              plant_data = data[data['Plant_ID'] == plant_id]  # Filter by plant ID
              plant_data = plant_data.sort_values(by='Timestamp')  # Sort by Timestamp
        
              # Convert the dataframe to numpy array, excluding 'Plant_ID' and 'Timestamp'
              plant_data_values = plant_data[features].values
        
              # Create sequences for this plant
              for i in range(len(plant_data_values) - seq_length):
                     seq = plant_data_values[i:i+seq_length, :]  # Features (all columns)
                     label = plant_data_values[i+seq_length, :]  # The next timestep's label (sensor values)
                     sequences.append(seq)
                     labels.append(label)
    
       return np.array(sequences), np.array(labels)

# Create sequences of data for LSTM 
seq_length = 3  # Number of timesteps in the past to predict the future
data = df[['Plant_ID', 'Timestamp'] + features] 
X, y = create_sequences_by_plant(data, seq_length)

# Split the dataset into training, validation, and testing sets (80% train, 10% validation, 10% test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, shuffle=False)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, shuffle=False)

# Convert to PyTorch tensors
X_train_tensor = torch.Tensor(X_train)
y_train_tensor = torch.Tensor(y_train)
X_val_tensor = torch.Tensor(X_val)
y_val_tensor = torch.Tensor(y_val)
X_test_tensor = torch.Tensor(X_test)
y_test_tensor = torch.Tensor(y_test)

# Create DataLoader for batching
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Define LSTM model
class LSTMModel(nn.Module):
       def __init__(self, input_size, hidden_size, num_layers, output_size):
              super(LSTMModel, self).__init__()
              self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
              self.fc = nn.Linear(hidden_size, output_size)  # Output the sensor readings for the next time step

       def forward(self, x):
              h0 = torch.zeros(num_layers, x.size(0), hidden_size).to(device)
              c0 = torch.zeros(num_layers, x.size(0), hidden_size).to(device)
        
              out, _ = self.lstm(x, (h0, c0))
              out = self.fc(out[:, -1, :])  # only need last output (next time step)
              return out

# Hyperparameters
input_size = len(features) 
hidden_size = 16  # LSTM hidden layer size
num_layers = 1 # Number of LSTM layers
output_size = len(features)  
num_epochs = 100 # Number of epochs
learning_rate = 0.0001  # Learning rate

# Initialize the model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = LSTMModel(input_size, hidden_size, num_layers, output_size).to(device)

# Loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# Training loop with validation loss
for epoch in range(num_epochs):
       model.train()
       for inputs, targets in train_loader:
              inputs, targets = inputs.to(device), targets.to(device)
        
              optimizer.zero_grad()
              outputs = model(inputs)
              loss = criterion(outputs, targets)
              loss.backward()
              optimizer.step()

       # Validation phase
       model.eval()
       val_loss = 0.0
       with torch.no_grad():
              for inputs, targets in val_loader:
                     inputs, targets = inputs.to(device), targets.to(device)
                     outputs = model(inputs)
                     val_loss += criterion(outputs, targets).item()

       # Calculate average validation loss
       val_loss /= len(val_loader)
    
       # Print training and validation loss at each epoch
       print(f'Epoch [{epoch+1}/{num_epochs}], Training Loss: {loss.item():.6f}, Validation Loss: {val_loss:.6f}')

# evaluate the model on the test set
model.eval()
with torch.no_grad():
       y_pred = []
       y_true = []
       for inputs, targets in test_loader:
              inputs, targets = inputs.to(device), targets.to(device)
        
              outputs = model(inputs)
              y_pred.append(outputs.cpu().numpy())
              y_true.append(targets.cpu().numpy())

       # Concatenate the predictions and true values
       y_pred = np.concatenate(y_pred, axis=0)
       y_true = np.concatenate(y_true, axis=0)

       y_true_rescaled = scaler.inverse_transform(y_true)
       y_pred_rescaled = scaler.inverse_transform(y_pred)

       # calculate MSE and RMSE on the rescaled values
       mse_per_feature = []
       rmse_per_feature = []

       for i in range(y_true_rescaled.shape[1]):
              mse = mean_squared_error(y_true_rescaled[:, i], y_pred_rescaled[:, i])  # MSE for each feature
              rmse = np.sqrt(mse)  # RMSE for each feature
    
              mse_per_feature.append(mse)
              rmse_per_feature.append(rmse)

       # Print the MSE and RMSE for each feature
       for i, (mse, rmse) in enumerate(zip(mse_per_feature, rmse_per_feature)):
              print(f"Feature {i} - MSE: {mse:.4f}, RMSE: {rmse:.4f}")
