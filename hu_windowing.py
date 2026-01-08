print("HU WINDOWING FILE STARTED")
import cv2
import numpy as np
import os

# -------------------------------
# STAGE 1: INTELLIGENT HU WINDOWING
# -------------------------------

def hu_windowing(image):
    # Convert to float for processing
    image = image.astype(np.float32)

    # Auto-detect liver HU using mean intensity
    mean_hu = np.mean(image)

    window_width = 400
    window_level = mean_hu

    lower = window_level - window_width / 2
    upper = window_level + window_width / 2

    # Apply window
    windowed = np.clip(image, lower, upper)

    # Normalize to 0–255
    windowed = (windowed - lower) / (upper - lower)
    windowed = (windowed * 255).astype(np.uint8)

    print("STAGE 1 COMPLETED: HU Windowing")
    print(f"Min: {windowed.min()}  Max: {windowed.max()}")

    return windowed


if __name__ == "__main__":
    # Read input image
    img_path = "data/input/liver_ct.png"
    image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print("ERROR: Image not found. Check path.")
        exit()

    output = hu_windowing(image)

    # Save output
    os.makedirs("outputs", exist_ok=True)
    cv2.imwrite("outputs/stage1_hu_windowing.png", output)

    print("Output saved: outputs/stage1_hu_windowing.png")
