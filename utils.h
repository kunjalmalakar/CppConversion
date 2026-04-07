#ifndef UTILS_H
#define UTILS_H

#include <opencv2/opencv.hpp>
#include <vector>
#include "types.h"

class Utils {
public:
    // 1. Mobile & Platform Image Conversion
    static cv::Mat convertToMat(unsigned char* data, int w, int h, int format);

    // 2. Pre-processing for AI (Resizing & Color Space)
    // Adding this fixes the red squiggle in spot_detector.cpp
    static cv::Mat preprocess_image(const cv::Mat& img, int target_size, ImageFormat format);

    // 3. AI Input Preparation (HWC to CHW format)
    static void image_to_tensor(const cv::Mat& img, std::vector<float>& output_tensor);

    // 4. TLC Specific Calculations
    static float calculate_rf(float y_center, float lane_top, float lane_bottom);
    static float calculate_intensity(const cv::Mat& spot_crop);

    // 5. Post-processing
    static void apply_nms(std::vector<Detection>& detections, float iou_threshold);
};

#endif // UTILS_H