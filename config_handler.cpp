#include "config_handler.h"

bool ConfigHandler::load(const std::string& modelDir) {
    if (modelDir.empty()) return false;

    // Fixed: Logic now appends to directory instead of treating path as a file
    laneConfig.modelPath = modelDir + "/yolov8n.onnx";
    laneConfig.confidenceThreshold = 0.25f;
    
    spotConfig.modelPath = modelDir + "/best_spot3.onnx";
    spotConfig.confidenceThreshold = 0.20f; // More sensitive for spots

    return true; 
}