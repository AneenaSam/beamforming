#pragma once

#include <string>
#include <vector>

namespace sycluca {

struct DeviceInfo {
    std::string name;
    std::string type;
};

std::vector<DeviceInfo> availableCpuDevices();
std::vector<DeviceInfo> availableGpuDevices();

}
