#include "densitometer_engine.h"
#include <mutex>

#ifdef _WIN32
    #define FFI_EXPORT __declspec(dllexport)
#else
    #define FFI_EXPORT __attribute__((visibility("default")))
#endif

static std::unique_ptr<DensitometerEngine> g_engine;
static std::vector<LaneResult> g_results;
static std::mutex g_ffi_mutex;

extern "C" {
    FFI_EXPORT bool init_engine(const char* model_dir) {
        std::lock_guard<std::mutex> lock(g_ffi_mutex);
        if (!g_engine) g_engine = std::make_unique<DensitometerEngine>();
        return g_engine->initialize(model_dir);
    }
    
    FFI_EXPORT int process_frame(unsigned char* data, int width, int height, int format) {
        std::lock_guard<std::mutex> lock(g_ffi_mutex);
        if (!g_engine) return -1;
        g_results = g_engine->processImage(data, width, height, format);
        int total = 0;
        for (const auto& l : g_results) total += (int)l.spots.size();
        return total;
    }

    FFI_EXPORT int get_lane_count() {
        std::lock_guard<std::mutex> lock(g_ffi_mutex);
        return (int)g_results.size();
    }

    FFI_EXPORT int get_spot_count_in_lane(int lane_idx) {
        std::lock_guard<std::mutex> lock(g_ffi_mutex);
        if (lane_idx >= 0 && lane_idx < (int)g_results.size()) 
            return (int)g_results[lane_idx].spots.size();
        return 0;
    }

    FFI_EXPORT float get_spot_rf(int lane_idx, int spot_idx) {
        std::lock_guard<std::mutex> lock(g_ffi_mutex);
        if (lane_idx >= 0 && lane_idx < (int)g_results.size() && 
            spot_idx >= 0 && spot_idx < (int)g_results[lane_idx].spots.size())
            return g_results[lane_idx].spots[spot_idx].rf_value;
        return -1.0f;
    }

    FFI_EXPORT float get_spot_intensity(int lane_idx, int spot_idx) {
        std::lock_guard<std::mutex> lock(g_ffi_mutex);
        if (lane_idx >= 0 && lane_idx < (int)g_results.size() && 
            spot_idx >= 0 && spot_idx < (int)g_results[lane_idx].spots.size())
            return g_results[lane_idx].spots[spot_idx].intensity;
        return -1.0f;
    }

    FFI_EXPORT void dispose_engine() {
        std::lock_guard<std::mutex> lock(g_ffi_mutex);
        g_engine.reset();
        g_results.clear();
    }
}