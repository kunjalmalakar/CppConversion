#ifndef TYPES_H
#define TYPES_H

#include <vector>
#include <string>

/**
 * @brief Enum to handle different image byte orderings.
 * Essential for supporting Flutter's camera stream across different platforms.
 */
enum class ImageFormat { 
    RGB = 0, 
    RGBA = 1, 
    BGRA = 2, 
    BGR = 3 
};

/**
 * @brief Represents a single detected object (Lane or Spot).
 */
struct Detection {
    float x1, y1, x2, y2;
    float confidence;
    int class_id;
    
    // Chemical analysis results (Calculated after detection)
    float rf_value = 0.0f;
    float intensity = 0.0f;
    float auc = 0.0f; 
};

/**
 * @brief Groups spots detected within a specific vertical lane.
 */
struct LaneResult {
    int lane_id;
    std::vector<Detection> spots;
};

/**
 * @brief Stores parameters for ONNX model sessions.
 */
struct ModelConfig {
    std::string modelPath;
    float confidenceThreshold = 0.25f;
    float iouThreshold = 0.45f;
    int inputSize = 640;
};

#endif // TYPES_H