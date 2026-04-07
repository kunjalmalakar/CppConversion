#include "densitometer_engine.h"
#include "utils.h"
#include <iostream>
#include <algorithm>

bool DensitometerEngine::initialize(const std::string& modelDir) {
    std::lock_guard<std::mutex> lock(engine_mutex);
    
    if (!config.load(modelDir)) {
        return false;
    }

    try {
        // Initialize the detectors using the configs we just loaded
        laneDetector = std::make_unique<LaneDetector>(config.getLaneConfig());
        spotDetector = std::make_unique<SpotDetector>(config.getSpotConfig());
        
        is_initialized = true;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[Engine] Initialization Error: " << e.what() << std::endl;
        return false;
    }
}

std::vector<LaneResult> DensitometerEngine::processImage(unsigned char* data, int w, int h, int format) {
    std::lock_guard<std::mutex> lock(engine_mutex);
    if (!is_initialized) return {};

    // Use our new converter to handle mobile camera formats
    cv::Mat frame = Utils::convertToMat(data, w, h, format);
    if (frame.empty()) return {};

    std::vector<Detection> lanes = laneDetector->detect(frame);
    std::sort(lanes.begin(), lanes.end(), [](const Detection& a, const Detection& b) {
        return a.x1 < b.x1;
    });

    std::vector<LaneResult> finalResults;
    for (size_t i = 0; i < lanes.size(); ++i) {
        cv::Rect roi(
            std::max(0, (int)lanes[i].x1), 
            std::max(0, (int)lanes[i].y1),
            std::min(frame.cols - (int)lanes[i].x1, (int)(lanes[i].x2 - lanes[i].x1)),
            std::min(frame.rows - (int)lanes[i].y1, (int)(lanes[i].y2 - lanes[i].y1))
        );

        if (roi.width <= 5 || roi.height <= 5) continue;

        cv::Mat laneCrop = frame(roi);
        std::vector<Detection> spots = spotDetector->detect_in_lane(laneCrop, lanes[i].y1);

        for (auto& spot : spots) {
            spot.rf_value = Utils::calculate_rf((spot.y1 + spot.y2) / 2.0f, lanes[i].y1, lanes[i].y2);
            // Local crop for intensity
            cv::Rect sRoi((int)(spot.x1 - lanes[i].x1), (int)(spot.y1 - lanes[i].y1), 
                          (int)(spot.x2 - spot.x1), (int)(spot.y2 - spot.y1));
            
            // Boundary checks
            sRoi &= cv::Rect(0, 0, laneCrop.cols, laneCrop.rows);
            if (sRoi.area() > 0) {
                spot.intensity = Utils::calculate_intensity(laneCrop(sRoi));
            }
        }

        LaneResult result;
        result.lane_id = (int)i;
        result.spots = spots;
        finalResults.push_back(result);
    }
    return finalResults;
}