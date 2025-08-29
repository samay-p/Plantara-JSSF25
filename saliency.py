import torch
import numpy as np
import cv2
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import matplotlib.pyplot as plt

# Function to load the image and model
def load_image(image_path, device):
       img = Image.open(image_path).convert('RGB')
       transform = transforms.Compose([
              transforms.Resize((224, 224)),
              transforms.ToTensor(),
              transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
       ])
       img_tensor = transform(img).unsqueeze(0).to(device)  
       return img, img_tensor

# Function to load model weights
def load_model_with_weights(weights_path, device, num_classes=9):
       # Load the EfficientNet-B0 model without pre-trained weights
       model = models.efficientnet_b0(weights=None).to(device)
    
       # Modify the final classifier layer to match the number of classes
       model.classifier[1] = torch.nn.Linear(in_features=1280, out_features=num_classes).to(device)
    
       # Load your custom weights
       model.load_state_dict(torch.load(weights_path, map_location=device))
       return model

# Function to generate saliency map
def generate_saliency_map(model, image_tensor, device):
       image_tensor.requires_grad_()  # Enable gradient computation on the input image
    
       # Forward pass
       model.eval()
       output = model(image_tensor)
       output_idx = output.argmax()  # Get the index of the highest predicted class
    
       # Zero all gradients before backward pass
       model.zero_grad()
    
       # Backward pass to calculate gradients
       output[0, output_idx].backward()  # Use the score of the predicted class
    
       # Get the gradients of the image with respect to the output
       saliency, _ = torch.max(image_tensor.grad.data.abs(), dim=1)
       saliency = saliency.squeeze().cpu().numpy()  # Remove the batch dimension
    
       return saliency

# Function to plot the saliency map on top of the image
def plot_saliency_map(img, saliency):
       # Convert image to numpy and scale it to [0, 255]
       img = np.array(img)
       saliency = np.uint8(255 * saliency)  # Convert saliency to [0, 255]
    
       # Resize saliency map to match image dimensions
       saliency_resized = cv2.resize(saliency, (img.shape[1], img.shape[0]))
    
       # Show the image and saliency map
       plt.imshow(img)
       plt.imshow(saliency_resized, cmap='jet', alpha=0.5)  # lay the saliency map on the image
       plt.colorbar()
       plt.show()

# Load the custom weights for the model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights_path = r"C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\saved_models\efficientnet_model.pth"  # model weights path
model = load_model_with_weights(weights_path, device)

# Load the image
image_path = r"C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\final_dataset_tomato\Early_Blight\Early_Blight[274].JPG"  # image path
img, img_tensor = load_image(image_path, device)

# Generate the saliency map
saliency = generate_saliency_map(model, img_tensor, device)

# Plot the saliency map on the image
plot_saliency_map(img, saliency)
