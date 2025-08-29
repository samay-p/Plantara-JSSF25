import os
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
from torch.cuda.amp import autocast

# Device setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Paths
base_checkpoint = r"C:\Users\samay\Downloads\sam_vit_b_01ec64.pth"
input_folder = r"input_path"
output_folder = r"output_path"

# Configuration
IMAGE_SIZE = 256
CENTER_SQUARE_SIZE = 20
half_square = CENTER_SQUARE_SIZE // 2
center_slice = (slice(128 - half_square, 128 + half_square),
                slice(128 - half_square, 128 + half_square))

class SAMProcessor:
    def __init__(self, checkpoint_path):
        self.model_type = "vit_b"
        self.sam = sam_model_registry[self.model_type](checkpoint=checkpoint_path)
        self.sam.to(device=device)
        self.mask_generator = SamAutomaticMaskGenerator(
            self.sam,
            points_per_side=6,
            points_per_batch=64,
            pred_iou_thresh=0.70,
            stability_score_thresh=0.70,
            crop_n_layers=0,
            crop_n_points_downscale_factor=1,
            min_mask_region_area=3000,
            output_mode="binary_mask"
        )
        self.lock = torch.cuda.amp.autocast(enabled=False) if torch.cuda.is_available() else None

    def filter_masks(self, masks):
        if not masks:
            return None

        mask_array = np.array([m['segmentation'] for m in masks])
        areas = mask_array.sum(axis=(1, 2))
        valid = (
            (areas >= (0.02 * IMAGE_SIZE ** 2)) &
            (mask_array[:, center_slice[0], center_slice[1]].any(axis=(1, 2))
        ))
        valid_masks = mask_array[valid]
        
        return np.bitwise_or.reduce(valid_masks) if valid_masks.any() else None

    @torch.inference_mode()
    def process_image(self, filename):
        image_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder, filename)
        
        image = cv2.imread(image_path)
        if image is None:
            return
            
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Thread-safe mask generation
        with self.lock, autocast():
            masks = self.mask_generator.generate(image_rgb)
        
        final_mask = self.filter_masks(masks)
        
        if final_mask is not None:
            masked = cv2.bitwise_and(image, image, mask=final_mask.astype(np.uint8))
        else:
            blurred = cv2.GaussianBlur(image, (0, 0), 3)
            masked = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
        
        cv2.imwrite(output_path, masked)

# Main execution
if __name__ == "__main__":
    os.makedirs(output_folder, exist_ok=True)
    processor = SAMProcessor(base_checkpoint)
    
    # Process images sequentially to ensure GPU safety
    for filename in os.listdir(input_folder):
        processor.process_image(filename)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("Processing complete.")
