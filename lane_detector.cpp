#include "lane_detector.h"
#include "utils.h"
#include <iostream>

#ifdef _WIN32
#include <codecvt>
#include <locale>
#endif

LaneDetector::LaneDetector(const ModelConfig& cfg) 
    : config(cfg), env(ORT_LOGGING_LEVEL_WARNING, "LaneDetector") {
    
    Ort::SessionOptions session_options;
    session_options.SetIntraOpNumThreads(2); 

    try {
        /**
         * POINT 1 & 5: Universal Path Handling
         * Ensuring Windows gets its WideStrings while Mobile uses standard UTF-8.
         */
#ifdef _WIN32
        std::wstring_convert<std::codecvt_utf8_utf16<wchar_t>> converter;
        std::wstring widePath = converter.from_bytes(config.modelPath);
        session = std::make_unique<Ort::Session>(env, widePath.c_str(), session_options);
#else
        session = std::make_unique<Ort::Session>(env, config.modelPath.c_str(), session_options);
#endif
        std::cout << "[LaneDetector] Model loaded successfully." << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[LaneDetector] Model Load Failed: " << e.what() << std::endl;
    }
}

std::vector<Detection> LaneDetector::detect(const cv::Mat& frame) {
    if (!session || frame.empty()) return {};

    // 1. Preprocess (Point 8: Optimized via Utils)
    // We use ImageFormat::RGB as the target for YOLOv8
    cv::Mat resized = Utils::preprocess_image(frame, config.inputSize, ImageFormat::RGB);
    
    std::vector<float> input_tensor_values;
    Utils::image_to_tensor(resized, input_tensor_values);

    // 2. Prepare Tensor (Point 8: Explicit casting for hardware acceleration)
    auto memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);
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

    // 4. YOLOv8 Output Parsing (Point 9: Standard Transposed Layout)
    float* raw_data = output_tensors[0].GetTensorMutableData<float>();
    auto shape = output_tensors[0].GetTensorTypeAndShapeInfo().GetShape();
    
    int rows = (int)shape[2];       // 8400 boxes
    int dimensions = (int)shape[1]; // 5 attributes (x, y, w, h, conf)

    std::vector<Detection> detections;
    float x_factor = (float)frame.cols / config.inputSize;
    float y_factor = (float)frame.rows / config.inputSize;

    for (int i = 0; i < rows; ++i) {
        // Access confidence at index 4 for YOLOv8-transposed format
        float confidence = raw_data[4 * rows + i]; 
        
        if (confidence >= config.confidenceThreshold) {
            float x = raw_data[0 * rows + i];
            float y = raw_data[1 * rows + i];
            float w = raw_data[2 * rows + i];
            float h = raw_data[3 * rows + i];

            Detection d;
            d.confidence = confidence;
            // Center-to-corner conversion + scaling back to original image size
            d.x1 = (x - 0.5f * w) * x_factor;
            d.y1 = (y - 0.5f * h) * y_factor;
            d.x2 = (x + 0.5f * w) * x_factor;
            d.y2 = (y + 0.5f * h) * y_factor;
            detections.push_back(d);
        }
    }

    // 5. Post-process (Non-Maximum Suppression)
    Utils::apply_nms(detections, config.iouThreshold);
    
    return detections;
}