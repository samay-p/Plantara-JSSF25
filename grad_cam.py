import torch
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision.models.efficientnet import EfficientNet_B0_Weights
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# Load Model Function
def load_model(weights_path, num_classes=9, device="cuda"):
       model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)  # Explicit weights
       model.classifier[1] = torch.nn.Linear(1280, num_classes)  # Modify classifier
       model.load_state_dict(torch.load(weights_path, map_location=device))  # Load trained weights
       model.to(device)
       model.eval()
       return model

# Apply Grad-CAM
def apply_gradcam(model, image_path, device):
       # Load and preprocess image
       transform = transforms.Compose([
              transforms.Resize((224, 224)),
              transforms.ToTensor(),
              transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
       ])

       image = Image.open(image_path).convert("RGB")
       input_tensor = transform(image).unsqueeze(0).to(device)

       # Define target layer for Grad-CAM (last conv layer)
       target_layer = model.features[-1]  # EfficientNet last convolutional block

       # Initialize Grad-CAM
       cam = GradCAM(model=model, target_layers=[target_layer])

       # Generate heatmap
       grayscale_cam = cam(input_tensor=input_tensor)[0]  # Get Grad-CAM output
       rgb_img = np.array(image) / 255.0  # Convert to 0-1 range

       # Resize heatmap to match input image size (224x224)
       grayscale_cam_resized = cv2.resize(grayscale_cam, (rgb_img.shape[1], rgb_img.shape[0]))

       # Visualize the heatmap on the image
       visualization = show_cam_on_image(rgb_img, grayscale_cam_resized, use_rgb=True)

       # Display results
       plt.figure(figsize=(8, 8))
       plt.imshow(visualization)
       plt.axis("off")
       plt.show()


# Main Execution
if __name__ == "__main__":
    weights_path = r"C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\saved_models\efficientnet_model.pth" # model path
    image_path = r"C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\final_dataset_tomato\Mosaic_Virus\Mosaic_Virus[347].JPG" # image path
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load trained model
    model = load_model(weights_path, num_classes=9, device=device)

    # Apply Grad-CAM
    apply_gradcam(model, image_path, device)
