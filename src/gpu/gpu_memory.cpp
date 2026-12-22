#include "gpu_pipeline.hpp"
#include <sstream>

namespace sycluca {

std::string gpuMemoryEstimate(std::size_t total_sensors) {
    const double covariance_complex_bytes =
        static_cast<double>(total_sensors) * static_cast<double>(total_sensors)
        * 8.0;
    std::ostringstream text;
    text.precision(3);
    text << covariance_complex_bytes / (1024.0 * 1024.0 * 1024.0)
         << " GiB covariance";
    return text.str();
}

}
