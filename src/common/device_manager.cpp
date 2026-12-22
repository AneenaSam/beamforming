#include "device_manager.hpp"

#ifdef BEAMFORMING_ENABLE_SYCL
#include <sycl/sycl.hpp>
#endif

namespace sycluca {

std::vector<DeviceInfo> availableCpuDevices() {
#ifdef BEAMFORMING_ENABLE_SYCL
    std::vector<DeviceInfo> devices;
    for (const auto& device : sycl::device::get_devices(sycl::info::device_type::cpu)) {
        devices.push_back({device.get_info<sycl::info::device::name>(), "CPU"});
    }
    return devices;
#else
    return {{"Native C++ CPU", "CPU"}};
#endif
}

std::vector<DeviceInfo> availableGpuDevices() {
#ifdef BEAMFORMING_ENABLE_SYCL
    std::vector<DeviceInfo> devices;
    for (const auto& device : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        devices.push_back({device.get_info<sycl::info::device::name>(), "GPU"});
    }
    return devices;
#else
    return {};
#endif
}

}
