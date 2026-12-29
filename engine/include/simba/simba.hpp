#pragma once

#include <string_view>

namespace simba {

// Foundation-level identity function used to verify the native build pipeline.
// Real tensor and inference APIs will be introduced in later milestones.
[[nodiscard]] std::string_view version() noexcept;

}  // namespace simba
