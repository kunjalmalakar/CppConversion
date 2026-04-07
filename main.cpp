#include <iostream>
#include <opencv2/opencv.hpp>
#include "densitometer_engine.h"
#include "types.h"

int main() {
    DensitometerEngine engine;

    // 1. Initialize the Engine
    // Point this to your data9.yaml
    std::cout << "--- Initializing Engine ---" << std::endl;
    if (!engine.initialize("data9.yaml")) {
        std::cerr << "CRITICAL: Engine failed to initialize. Check model paths!" << std::endl;
        return -1;
    }

    // 2. Load your test image
    std::string test_image_path = "opsir61.jpeg";
    cv::Mat img = cv::imread(test_image_path);
    if (img.empty()) {
        std::cerr << "CRITICAL: Could not find " << test_image_path << std::endl;
        return -1;
    }

    // 3. Process the Image
    std::cout << "--- Processing Image: " << test_image_path << " ---" << std::endl;
    // Pass the raw data pointer (exactly how Flutter will do it)
    auto results = engine.processImage(img.data, img.cols, img.rows);

    // 4. Print Results (Replacing your Python 'print(df)')
    std::cout << "\nFound " << results.size() << " Lanes." << std::endl;
    
    for (const auto& lane : results) {
        std::cout << "\nLane #" << lane.lane_id << " contains " << lane.spots.size() << " spots:" << std::endl;
        std::cout << "Spot# | Rf Value | Intensity | AUC" << std::endl;
        std::cout << "------------------------------------" << std::endl;
        
        int count = 1;
        for (const auto& spot : lane.spots) {
            printf("%d     | %.3f    | %.2f     | %.4f\n", 
                   count++, spot.rf_value, spot.intensity, spot.auc);
        }
    }

    std::cout << "\n--- Test Complete ---" << std::endl;
    return 0;
}