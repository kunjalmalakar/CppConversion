from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# For loading the yolo models
model_lane = YOLO("yolov8n.pt")
model_spot = YOLO("best_spot3.pt")

# Function to calculate the Rf values
def calculate_rf(spots, lane_height):
    rf_values = []
    for spot in spots:
        x1, y1, x2, y2, conf, cls = spot
        spot_center_y = (y1 + y2) / 2
        rf = spot_center_y / lane_height
        rf_values.append((rf, conf))
    return rf_values

# New Funtion to calculate Area under Curve 
def calculate_aoc(x_vals, y_vals):
    """Calculates AOC for a single Gaussian peak"""
    return float(np.trapezoid(y_vals, x_vals))

# Main function
def process_lane_image(img_path):
    # Reads the image
    image = cv2.imread(img_path)
    lane_height = image.shape[0]

    # Spot detection
    results = model_spot(image, conf=0.001)
    spots = results[0].boxes.data.cpu().numpy()  # x1,y1,x2,y2,conf,cls
    spot_intensities = []

    for spot in spots:
        x1, y1, x2, y2, conf, cls = spot

    #To covert to greyscale (new modification done on 3/1/26)
        spot_crop = image[int(y1):int(y2), int(x1):int(x2)]
        gray = cv2.cvtColor(spot_crop, cv2.COLOR_BGR2GRAY)
        intensity = np.mean(255 - gray)
        spot_intensities.append(intensity)


    # Calculates Rf values
    rf_values = calculate_rf(spots, lane_height)

    # Sort by Rf
    rf_values.sort(key=lambda x: x[0])

    # Generate chromatogram-ish plots
    x = [rf for rf, _ in rf_values]
    y = spot_intensities  # scale intensities

    aoc_list = []   # NEW LIST TO STORE INDIVIDUAL AOC VALUES

    plt.figure(figsize=(8,5))
    for xi, yi in zip(x, y):
        peak_x = np.linspace(xi - 0.02, xi + 0.02, 100)
        peak_y = yi * np.exp(-((peak_x - xi) ** 2) / (2 * 0.005 ** 2))

        # CALCULATE AOC FOR THIS PEAK
        aoc_val = calculate_aoc(peak_x, peak_y)
        aoc_list.append(round(aoc_val, 4))

        plt.plot(peak_x, peak_y, color="red")
        plt.fill_between(peak_x, peak_y, alpha=0.3, color="red")

    plt.title("TLC Densitogram")
    plt.xlabel("Rf Value")
    plt.ylabel("Intensity")
    plt.grid(True)
    plt.show()
    plt.show(block=False)

    # Updated Table with Coulmn for AUC
    df = pd.DataFrame({
        "Spot #": range(1, len(rf_values) + 1),
        "Rf Value": [round(rf, 3) for rf, _ in rf_values],
        "Intensity (conf)": [round(conf, 3) for _, conf in rf_values], #intensity refers to confidence, this column is just for testing purposes not scientific
        "AUC": aoc_list
    })

    print(df)
    return df
# Run on test lane images
img_path = "opsir61.jpeg" #has to be selected locally
results_table = process_lane_image(img_path)

