import os
import io
from rembg import remove
from PIL import Image, ImageOps

def process_image(input_path, output_path):
    # Read the image in binary format
    with open(input_path, "rb") as f:
        input_data = f.read()

    # Remove the background using rembg 
    output_data = remove(input_data)

    # Open the resulting image and ensure it's in RGBA mode 
    img = Image.open(io.BytesIO(output_data)).convert("RGBA")

    # Create a new image with a black background (same size as the input image)
    black_bg = Image.new("RGBA", img.size, (0, 0, 0, 255))

    # Insert the leaf image onto the black background using the alpha channel as mask
    final_img = Image.alpha_composite(black_bg, img)

    # Save the final image as PNG to preserve transparency
    # Later saved as jpg since that is input format
    final_img.save(output_path, "PNG")
    print(f"Processed {os.path.basename(input_path)}")


def process_folder(input_folder, output_folder):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Iterate over all files in the input folder
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)
            try:
                process_image(input_path, output_path)
            except Exception as e:
                print(f"Error processing {filename}: {e}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Process a folder of images by removing the background and filling it with black."
    )
    parser.add_argument("input_folder", help="Path to the folder containing the input images.")
    parser.add_argument("output_folder", help="Path to the folder where processed images will be saved.")
    args = parser.parse_args()

    process_folder(args.input_folder, args.output_folder)
