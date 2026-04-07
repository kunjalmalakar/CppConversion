#ifndef CONFIG_HANDLER_H
#define CONFIG_HANDLER_H

#include <string>
#include "types.h"

class ConfigHandler {
public:
    ConfigHandler() {}
    bool load(const std::string& path);
    
    ModelConfig getLaneConfig() const { return laneConfig; }
    ModelConfig getSpotConfig() const { return spotConfig; }

private:
    ModelConfig spotConfig;
    ModelConfig laneConfig;
};

#endif