#ifndef SPOT_DETECTOR_H
#define SPOT_DETECTOR_H

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include "types.h"
#include <memory>
#include <vector>

class SpotDetector {
public:
    /**
     * @brief Constructor for the Spot Detector AI.
     * @param config Configuration containing model path, input size, and thresholds.
     */
    explicit SpotDetector(const ModelConfig& config);
    
    // RAII handles cleanup, so no manual destructor is needed
    ~SpotDetector() = default;

    /**
     * @brief Detects chemical spots within a specific lane crop.
     * @param lane_crop The cropped vertical image of a single lane.
     * @param lane_y_offset The Y-coordinate of the lane's top for global mapping.
     * @return A vector of detected spots with global image coordinates.
     */
    std::vector<Detection> detect_in_lane(const cv::Mat& lane_crop, float lane_y_offset);

private:
    // Core ONNX Runtime components
    Ort::Env env;
    std::unique_ptr<Ort::Session> session;
    ModelConfig config;

    /** * Model I/O node names. 
     * Note: These must match the names assigned during your YOLOv8 export.
     * Standard Ultralytics exports use "images" and "output0".
     */
    std::vector<const char*> input_node_names = {"images"};
    std::vector<const char*> output_node_names = {"output0"};
};

#endif // SPOT_DETECTOR_H