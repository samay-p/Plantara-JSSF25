import cv2
import numpy as np
import os
import glob

def segment_leaf(image_path, output_path):
    # Read the image
    img = cv2.imread(image_path)
    
    # Convert to HSV color space (better for color segmentation)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define HSV ranges for leaf colors (green, brown, yellow)
    lower_green = np.array([25, 40, 40])     # Lower bound for green hues
    upper_green = np.array([90, 255, 255])   # Upper bound for green hues
    lower_brown = np.array([10, 30, 20])     # Lower bound for brown/yellow
    upper_brown = np.array([30, 255, 255])  # Upper bound for brown/yellow
    
    # Create masks for leaf colors
    mask_green = cv2.inRange(hsv, lower_green, upper_green)
    mask_brown = cv2.inRange(hsv, lower_brown, upper_brown)
    combined_mask = cv2.bitwise_or(mask_green, mask_brown)
    
    # Refine the mask using morphological operations
    kernel = np.ones((5,5), np.uint8)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)  # Close small holes
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)   # Remove noise
    
    # Find the largest contour (assumed to be the leaf)
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(combined_mask)
        cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
    else:
        mask = combined_mask  # Fallback if no contours found
    
    # Replace background with black
    result = cv2.bitwise_and(img, img, mask=mask)
    result[mask == 0] = (0, 0, 0)  # Set background to black
    
    # Save the result
    cv2.imwrite(output_path, result)

# Batch process all images in a folder
input_folder = r"input_path"    
output_folder = r"output_path" 

os.makedirs(output_folder, exist_ok=True)
image_paths = glob.glob(os.path.join(input_folder, "*.*"))

for i, image_path in enumerate(image_paths):
    output_path = os.path.join(output_folder, os.path.basename(image_path))
    segment_leaf(image_path, output_path)
    print(f"Processed {i+1}/{len(image_paths)}: {image_path}")

print("Segmentation complete.")
