#ifndef DENSITOMETER_ENGINE_H
#define DENSITOMETER_ENGINE_H

#include "types.h"
#include "config_handler.h"
#include "lane_detector.h" // <--- Add this
#include "spot_detector.h" // <--- Add this
#include <opencv2/opencv.hpp>
#include <mutex>
#include <memory>

class DensitometerEngine {
public:
    DensitometerEngine() = default;
    bool initialize(const std::string& modelDir); 
    std::vector<LaneResult> processImage(unsigned char* imageData, int width, int height, int format);

private:
    std::mutex engine_mutex;
    ConfigHandler config;
    
    // Define the detectors as smart pointers (RAII)
    std::unique_ptr<LaneDetector> laneDetector; // <--- This fixes line 14
    std::unique_ptr<SpotDetector> spotDetector; // <--- This fixes line 15
    
    bool is_initialized = false;
};

#endif