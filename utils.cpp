#include "utils.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>

// This function was missing from your .cpp, causing the Linker error!
cv::Mat Utils::preprocess_image(const cv::Mat& img, int target_size, ImageFormat format) {
    if (img.empty()) return cv::Mat();

    cv::Mat converted;
    // Handle different input formats from mobile/desktop
    switch (format) {
        case ImageFormat::RGBA:
            cv::cvtColor(img, converted, cv::COLOR_RGBA2RGB);
            break;
        case ImageFormat::BGRA:
            cv::cvtColor(img, converted, cv::COLOR_BGRA2RGB);
            break;
        case ImageFormat::BGR:
            cv::cvtColor(img, converted, cv::COLOR_BGR2RGB);
            break;
        default:
            converted = img.clone();
            break;
    }

    cv::Mat resized;
    cv::resize(converted, resized, cv::Size(target_size, target_size));
    return resized;
}

cv::Mat Utils::convertToMat(unsigned char* data, int w, int h, int format) {
    if (!data) return cv::Mat();
    
    cv::Mat frame;
    if (format == 1) { // RGBA
        cv::Mat rgba(h, w, CV_8UC4, data);
        cv::cvtColor(rgba, frame, cv::COLOR_RGBA2RGB);
    } else if (format == 2) { // BGRA
        cv::Mat bgra(h, w, CV_8UC4, data);
        cv::cvtColor(bgra, frame, cv::COLOR_BGRA2RGB);
    } else { // BGR/Default
        frame = cv::Mat(h, w, CV_8UC3, data).clone();
    }
    return frame;
}

void Utils::image_to_tensor(const cv::Mat& img, std::vector<float>& output_tensor) {
    cv::Mat float_img;
    img.convertTo(float_img, CV_32FC3, 1.0f / 255.0f);
    
    std::vector<cv::Mat> channels(3);
    cv::split(float_img, channels);

    output_tensor.clear();
    output_tensor.reserve(img.total() * 3);
    for (int i = 0; i < 3; ++i) {
        output_tensor.insert(output_tensor.end(), (float*)channels[i].datastart, (float*)channels[i].dataend);
    }
}

float Utils::calculate_rf(float y_center, float lane_top, float lane_bottom) {
    float height = std::abs(lane_bottom - lane_top);
    return (height < 1e-5) ? 0.0f : (y_center - lane_top) / height;
}

float Utils::calculate_intensity(const cv::Mat& spot_crop) {
    if (spot_crop.empty()) return 0.0f;
    cv::Mat gray;
    if (spot_crop.channels() == 3) cv::cvtColor(spot_crop, gray, cv::COLOR_RGB2GRAY);
    else gray = spot_crop;
    
    cv::Scalar mean_val = cv::mean(255 - gray);
    return (float)mean_val[0];
}

void Utils::apply_nms(std::vector<Detection>& detections, float iou_threshold) {
    if (detections.empty()) return;
    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    for (auto& d : detections) {
        boxes.push_back(cv::Rect(cv::Point((int)d.x1, (int)d.y1), cv::Point((int)d.x2, (int)d.y2)));
        scores.push_back(d.confidence);
    }
    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, scores, 0.1f, iou_threshold, indices);
    
    std::vector<Detection> result;
    for (int idx : indices) result.push_back(detections[idx]);
    detections = result;
}