#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace simba {

struct RuntimeConfig {
    std::uint32_t vocab_size{};
    std::uint32_t context_length{};
    std::uint32_t d_model{};
    std::uint32_t n_layers{};
    std::uint32_t n_heads{};
    std::uint32_t n_kv_heads{};
    float rope_theta{};
};

struct Tensor {
    std::vector<std::uint32_t> shape;
    std::vector<float> values;
};

// temperature == 0 selects the most likely token (greedy). top_k == 0 and top_p == 1 disable
// those filters.
struct SamplingConfig {
    float temperature{0.0F};
    std::uint32_t top_k{0};
    float top_p{1.0F};
    std::uint64_t seed{0};
};

class Runtime {
public:
    static Runtime load(const std::string& path);
    std::vector<std::uint32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::uint32_t>& ids) const;
    std::vector<float> logits(const std::vector<std::uint32_t>& ids) const;
    std::vector<float> logits_cached(const std::vector<std::uint32_t>& ids) const;
    std::string generate(const std::string& prompt, std::uint32_t max_new_tokens) const;
    bool generate_stream(const std::string& prompt, std::uint32_t max_new_tokens,
        const std::function<bool(const std::string&)>& on_text,
        const std::function<bool()>& should_stop = {},
        const SamplingConfig& sampling = {}) const;
    const RuntimeConfig& config() const noexcept { return config_; }

private:
    RuntimeConfig config_;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> merges_;
    std::vector<std::vector<std::uint8_t>> token_bytes_;
    std::unordered_map<std::string, Tensor> tensors_;
    const Tensor& tensor(const std::string& name) const;
};

}  // namespace simba
