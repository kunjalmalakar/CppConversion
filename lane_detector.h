#ifndef LANE_DETECTOR_H
#define LANE_DETECTOR_H

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include "types.h"
#include <memory>
#include <vector>

class LaneDetector {
public:
    /**
     * @brief Constructor for the Lane Detector (YOLOv8).
     * @param config Configuration containing the path to lane_model.onnx, input size, and thresholds.
     */
    explicit LaneDetector(const ModelConfig& config);
    
    // RAII handles session cleanup; no manual destructor needed
    ~LaneDetector() = default;

    /**
     * @brief Detects vertical TLC lanes in the provided frame.
     * @param frame The input image (converted to RGB/BGR via Utils).
     * @return A vector of detected lane boxes.
     */
    std::vector<Detection> detect(const cv::Mat& frame);

private:
    // Core ONNX Runtime components
    Ort::Env env;
    std::unique_ptr<Ort::Session> session;
    ModelConfig config;

    /** * Model I/O node names. 
     * Default YOLOv8 exports use "images" and "output0".
     */
    std::vector<const char*> input_node_names = {"images"};
    std::vector<const char*> output_node_names = {"output0"};
};

#endif // LANE_DETECTOR_H