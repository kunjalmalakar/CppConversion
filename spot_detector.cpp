#include "spot_detector.h"
#include "utils.h"
#include <iostream>

// Standard C++ wide-string conversion (Windows Only)
#ifdef _WIN32
#include <codecvt>
#include <locale>
#endif

SpotDetector::SpotDetector(const ModelConfig& cfg) 
    : config(cfg), env(ORT_LOGGING_LEVEL_WARNING, "SpotDetector") {
    
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(2); 
    session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    try {
        /**
         * POINT 1 & 5: Universal Path Handling
         */
#ifdef _WIN32
        std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> converter;
        std::wstring widePath = converter.from_bytes(config.modelPath);
        session = std::make_unique<Ort::Session>(env, widePath.c_str(), session_options);
#else
        session = std::make_unique<Ort::Session>(env, config.modelPath.c_str(), session_options);
#endif
        std::cout << "[SpotDetector] Model loaded from: " << config.modelPath << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[SpotDetector] Model Load Failed: " << e.what() << std::endl;
    }
}

std::vector<Detection> SpotDetector::detect_in_lane(const cv::Mat& lane_crop, float lane_y_offset) {
    // POINT 10: Lifecycle check
    if (!session || lane_crop.empty()) return {};

    /**
     * FIX FOR RED SQUIGGLE:
     * Ensure the second parameter (targetSize) matches the header.
     * We pass config.inputSize (int) and ImageFormat::RGB (Enum).
     */
    cv::Mat resized = Utils::preprocess_image(lane_crop, config.inputSize, ImageFormat::RGB);
    
    std::vector<float> input_tensor_values;
    Utils::image_to_tensor(resized, input_tensor_values);

    // 2. Prepare ONNX Input
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
    
    // POINT 8: Explicit casting for mobile performance
    std::vector<int64_t> input_shape = {1, 3, (int64_t)config.inputSize, (int64_t)config.inputSize};
    
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, 
        input_tensor_values.data(), 
        input_tensor_values.size(), 
        input_shape.data(), 
        input_shape.size());

    // 3. Inference
    auto output_tensors = session->Run(
        Ort::RunOptions{nullptr}, 
        input_node_names.data(), &input_tensor, 1, 
        output_node_names.data(), 1);

    // 4. Parse YOLOv8 Output (POINT 9: Robust Parsing)
    float* raw_data = output_tensors[0].GetTensorMutableData<float>();
    auto shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    
    int rows = (int)shape[2];       // 8400
    int dimensions = (int)shape[1]; // 5

    std::vector<Detection> detections;
    float x_factor = (float)lane_crop.cols / config.inputSize;
    float y_factor = (float)lane_crop.rows / config.inputSize;

    for (int i = 0; i < rows; ++i) {
        float confidence = raw_data[4 * rows + i]; 

        if (confidence >= config.confidenceThreshold) {
            float x = raw_data[0 * rows + i];
            float y = raw_data[1 * rows + i];
            float w = raw_data[2 * rows + i];
            float h = raw_data[3 * rows + i];

            Detection d;
            d.confidence = confidence;
            
            // Convert to Global Coordinates using lane_y_offset
            d.x1 = (x - 0.5f * w) * x_factor;
            d.y1 = ((y - 0.5f * h) * y_factor) + lane_y_offset;
            d.x2 = (x + 0.5f * w) * x_factor;
            d.y2 = ((y + 0.5f * h) * y_factor) + lane_y_offset;

            detections.push_back(d);
        }
    }

    // 5. Cleanup
    Utils::apply_nms(detections, config.iouThreshold);

    return detections;
}