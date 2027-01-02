#include "simba/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

namespace simba {
namespace {

template <typename T> T read_value(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("truncated SIMBA file");
    return value;
}

std::string read_string(std::istream& in, std::size_t size) {
    if (size > 1'000'000) throw std::runtime_error("SIMBA string is too large");
    std::string value(size, '\0');
    in.read(value.data(), static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("truncated SIMBA string");
    return value;
}

std::size_t checked_elements(const std::vector<std::uint32_t>& shape) {
    std::size_t total = 1;
    for (const auto dim : shape) {
        if (dim == 0 || total > std::numeric_limits<std::size_t>::max() / dim)
            throw std::runtime_error("invalid SIMBA tensor dimensions");
        total *= dim;
    }
    return total;
}

using Matrix = std::vector<float>;

Matrix linear(const Matrix& x, std::size_t rows, std::size_t input,
              const Tensor& weight, std::size_t output) {
    if (weight.shape != std::vector<std::uint32_t>{static_cast<std::uint32_t>(output), static_cast<std::uint32_t>(input)} ||
        x.size() != rows * input) throw std::runtime_error("SIMBA linear tensor shape mismatch");
    Matrix y(rows * output, 0.0F);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t o = 0; o < output; ++o) {
            float sum = 0.0F;
            for (std::size_t i = 0; i < input; ++i)
                sum += x[r * input + i] * weight.values[o * input + i];
            y[r * output + o] = sum;
        }
    return y;
}

void rms_norm(Matrix& x, std::size_t rows, std::size_t dim, const Tensor& weight) {
    if (weight.shape != std::vector<std::uint32_t>{static_cast<std::uint32_t>(dim)})
        throw std::runtime_error("SIMBA RMSNorm shape mismatch");
    for (std::size_t r = 0; r < rows; ++r) {
        float mean = 0.0F;
        for (std::size_t i = 0; i < dim; ++i) mean += x[r * dim + i] * x[r * dim + i];
        mean /= static_cast<float>(dim);
        const float scale = 1.0F / std::sqrt(mean + 1.0e-6F);
        for (std::size_t i = 0; i < dim; ++i) x[r * dim + i] = x[r * dim + i] * scale * weight.values[i];
    }
}

void apply_rope(Matrix& x, std::size_t seq, std::size_t heads, std::size_t head_dim, float theta) {
    for (std::size_t pos = 0; pos < seq; ++pos)
        for (std::size_t head = 0; head < heads; ++head)
            for (std::size_t pair = 0; pair < head_dim / 2; ++pair) {
                const float inv = 1.0F / std::pow(theta, static_cast<float>(2 * pair) / static_cast<float>(head_dim));
                const float angle = static_cast<float>(pos) * inv;
                const float c = std::cos(angle), s = std::sin(angle);
                const std::size_t base = (pos * heads + head) * head_dim + pair * 2;
                const float a = x[base], b = x[base + 1];
                x[base] = a * c - b * s;
                x[base + 1] = b * c + a * s;
            }
}

std::string utf8_replace_invalid(const std::string& input) {
    static constexpr char replacement[] = "\xEF\xBF\xBD";
    std::string output;
    output.reserve(input.size());
    const auto* bytes = reinterpret_cast<const unsigned char*>(input.data());
    std::size_t i = 0;
    while (i < input.size()) {
        const unsigned char lead = bytes[i];
        if (lead <= 0x7F) { output.push_back(static_cast<char>(lead)); ++i; continue; }
        std::size_t count = 0;
        std::uint32_t codepoint = 0;
        if (lead >= 0xC2 && lead <= 0xDF) { count = 2; codepoint = lead & 0x1F; }
        else if (lead >= 0xE0 && lead <= 0xEF) { count = 3; codepoint = lead & 0x0F; }
        else if (lead >= 0xF0 && lead <= 0xF4) { count = 4; codepoint = lead & 0x07; }
        else { output.append(replacement, 3); ++i; continue; }
        if (i + count > input.size()) { output.append(replacement, 3); break; }
        std::size_t valid = 1;
        for (; valid < count; ++valid) {
            const unsigned char next = bytes[i + valid];
            if ((next & 0xC0) != 0x80) break;
            codepoint = (codepoint << 6) | (next & 0x3F);
        }
        if (valid != count) { output.append(replacement, 3); ++i; continue; }
        const bool invalid = (count == 3 && codepoint < 0x800) ||
            (count == 4 && codepoint < 0x10000) ||
            (codepoint >= 0xD800 && codepoint <= 0xDFFF) || codepoint > 0x10FFFF;
        if (invalid) { output.append(replacement, 3); ++i; continue; }
        output.append(input, i, count);
        i += count;
    }
    return output;
}


std::size_t utf8_complete_prefix(const std::string& input) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(input.data());
    std::size_t i = 0;
    while (i < input.size()) {
        const unsigned char lead = bytes[i];
        if (lead <= 0x7F) { ++i; continue; }
        std::size_t count = 0;
        std::uint32_t codepoint = 0;
        if (lead >= 0xC2 && lead <= 0xDF) { count = 2; codepoint = lead & 0x1F; }
        else if (lead >= 0xE0 && lead <= 0xEF) { count = 3; codepoint = lead & 0x0F; }
        else if (lead >= 0xF0 && lead <= 0xF4) { count = 4; codepoint = lead & 0x07; }
        else { ++i; continue; }
        if (i + count > input.size()) break;
        std::size_t j = 1;
        for (; j < count; ++j) {
            const unsigned char next = bytes[i + j];
            if ((next & 0xC0) != 0x80) break;
            codepoint = (codepoint << 6) | (next & 0x3F);
        }
        if (j != count) { ++i; continue; }
        const bool invalid = (count == 3 && codepoint < 0x800) ||
            (count == 4 && codepoint < 0x10000) ||
            (codepoint >= 0xD800 && codepoint <= 0xDFFF) || codepoint > 0x10FFFF;
        if (invalid) { ++i; continue; }
        i += count;
    }
    return i;
}

std::uint32_t select_token(const std::vector<float>& logits, const SamplingConfig& sampling,
                           std::mt19937_64& rng) {
    if (sampling.temperature <= 0.0F)
        return static_cast<std::uint32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));

    // IDs 0, 1 and 3 are padding, beginning-of-text and unknown: never sample them.
    std::vector<std::uint32_t> candidates{2};
    for (std::uint32_t id = 4; id < logits.size(); ++id) candidates.push_back(id);
    std::stable_sort(candidates.begin(), candidates.end(),
        [&logits](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });
    if (sampling.top_k > 0 && sampling.top_k < candidates.size()) candidates.resize(sampling.top_k);

    std::vector<double> weights(candidates.size());
    const double maximum = logits[candidates.front()];
    double total = 0.0;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        weights[i] = std::exp((logits[candidates[i]] - maximum) / sampling.temperature);
        total += weights[i];
    }
    // Nucleus filter: keep the smallest leading set whose probability reaches top_p.
    std::size_t kept = 0;
    double mass = 0.0;
    while (kept < candidates.size()) {
        mass += weights[kept++];
        if (mass >= sampling.top_p * total) break;
    }
    // Built from raw bits so a seed gives the same draw with every standard library.
    double target = static_cast<double>(rng() >> 11) * (1.0 / 9007199254740992.0) * mass;
    for (std::size_t i = 0; i < kept; ++i) {
        target -= weights[i];
        if (target < 0.0) return candidates[i];
    }
    return candidates[kept - 1];
}

struct LayerKVCache {
    std::vector<float> keys;
    std::vector<float> values;
};

const Tensor& find_tensor(
    const std::unordered_map<std::string, Tensor>& tensors, const std::string& name) {
    const auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("missing SIMBA tensor: " + name);
    return it->second;
}

void apply_rope_at_position(
    Matrix& x, std::size_t heads, std::size_t head_dim, float theta, std::size_t position) {
    for (std::size_t head = 0; head < heads; ++head)
        for (std::size_t pair = 0; pair < head_dim / 2; ++pair) {
            const float inverse = 1.0F /
                std::pow(theta, static_cast<float>(2 * pair) / static_cast<float>(head_dim));
            const float angle = static_cast<float>(position) * inverse;
            const float cosine = std::cos(angle), sine = std::sin(angle);
            const std::size_t base = head * head_dim + pair * 2;
            const float a = x[base], b = x[base + 1];
            x[base] = a * cosine - b * sine;
            x[base + 1] = b * cosine + a * sine;
        }
}

std::vector<float> forward_cached_token(
    std::uint32_t token_id, std::size_t position, const RuntimeConfig& c,
    const std::unordered_map<std::string, Tensor>& tensors,
    std::vector<LayerKVCache>& caches) {
    if (position >= c.context_length) throw std::runtime_error("KV cache exceeds model context");
    if (token_id >= c.vocab_size) throw std::runtime_error("prompt token outside vocabulary");

    const std::size_t dim = c.d_model;
    const std::size_t heads = c.n_heads;
    const std::size_t kv_heads = c.n_kv_heads;
    const std::size_t head_dim = dim / heads;
    const std::size_t kv_dim = kv_heads * head_dim;
    const std::size_t hidden = 4 * dim;
    if (caches.size() != c.n_layers) throw std::runtime_error("KV cache layer count mismatch");

    const auto& embedding = find_tensor(tensors, "token_embedding.weight");
    if (embedding.shape != std::vector<std::uint32_t>{c.vocab_size, c.d_model})
        throw std::runtime_error("embedding shape mismatch");
    Matrix x(dim);
    std::copy_n(
        embedding.values.begin() + static_cast<std::ptrdiff_t>(token_id * dim),
        dim, x.begin());

    for (std::size_t layer = 0; layer < c.n_layers; ++layer) {
        const std::string prefix = "blocks." + std::to_string(layer) + ".";
        auto& cache = caches[layer];
        if (cache.keys.size() != position * kv_dim || cache.values.size() != position * kv_dim)
            throw std::runtime_error("KV cache position mismatch");

        Matrix residual = x;
        Matrix norm = x;
        rms_norm(norm, 1, dim, find_tensor(tensors, prefix + "attention_norm.weight"));
        Matrix q = linear(norm, 1, dim, find_tensor(tensors, prefix + "attention.q_proj.weight"), dim);
        Matrix k = linear(norm, 1, dim, find_tensor(tensors, prefix + "attention.k_proj.weight"), kv_dim);
        Matrix v = linear(norm, 1, dim, find_tensor(tensors, prefix + "attention.v_proj.weight"), kv_dim);
        apply_rope_at_position(q, heads, head_dim, c.rope_theta, position);
        apply_rope_at_position(k, kv_heads, head_dim, c.rope_theta, position);
        cache.keys.insert(cache.keys.end(), k.begin(), k.end());
        cache.values.insert(cache.values.end(), v.begin(), v.end());

        Matrix attended(dim, 0.0F);
        const std::size_t repeat = heads / kv_heads;
        for (std::size_t h = 0; h < heads; ++h) {
            const std::size_t kv_head = h / repeat;
            std::vector<float> scores(position + 1);
            float maximum = -std::numeric_limits<float>::infinity();
            for (std::size_t t = 0; t <= position; ++t) {
                float score = 0.0F;
                const std::size_t key_base = t * kv_dim + kv_head * head_dim;
                const std::size_t query_base = h * head_dim;
                for (std::size_t j = 0; j < head_dim; ++j)
                    score += q[query_base + j] * cache.keys[key_base + j];
                scores[t] = score / std::sqrt(static_cast<float>(head_dim));
                maximum = std::max(maximum, scores[t]);
            }
            float denominator = 0.0F;
            for (auto& score : scores) {
                score = std::exp(score - maximum);
                denominator += score;
            }
            for (std::size_t t = 0; t <= position; ++t) {
                const float weight = scores[t] / denominator;
                const std::size_t value_base = t * kv_dim + kv_head * head_dim;
                const std::size_t output_base = h * head_dim;
                for (std::size_t j = 0; j < head_dim; ++j)
                    attended[output_base + j] += weight * cache.values[value_base + j];
            }
        }

        x = linear(attended, 1, dim, find_tensor(tensors, prefix + "attention.out_proj.weight"), dim);
        for (std::size_t i = 0; i < dim; ++i) x[i] += residual[i];

        residual = x;
        norm = x;
        rms_norm(norm, 1, dim, find_tensor(tensors, prefix + "feed_forward_norm.weight"));
        Matrix gate = linear(norm, 1, dim, find_tensor(tensors, prefix + "feed_forward.gate.weight"), hidden);
        Matrix up = linear(norm, 1, dim, find_tensor(tensors, prefix + "feed_forward.up.weight"), hidden);
        for (std::size_t i = 0; i < hidden; ++i)
            gate[i] = (gate[i] / (1.0F + std::exp(-gate[i]))) * up[i];
        Matrix down = linear(gate, 1, hidden, find_tensor(tensors, prefix + "feed_forward.down.weight"), dim);
        for (std::size_t i = 0; i < dim; ++i) x[i] = down[i] + residual[i];
    }

    rms_norm(x, 1, dim, find_tensor(tensors, "final_norm.weight"));
    Matrix output = linear(x, 1, dim, find_tensor(tensors, "output.weight"), c.vocab_size);
    return output;
}

}  // namespace

Runtime Runtime::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open SIMBA model: " + path);
    const std::string magic = read_string(in, 8);
    if (magic != std::string("SIMBA01\0", 8)) throw std::runtime_error("invalid SIMBA magic");
    if (read_value<std::uint32_t>(in) != 1) throw std::runtime_error("unsupported SIMBA version");
    Runtime result;
    result.config_.vocab_size = read_value<std::uint32_t>(in);
    result.config_.context_length = read_value<std::uint32_t>(in);
    result.config_.d_model = read_value<std::uint32_t>(in);
    result.config_.n_layers = read_value<std::uint32_t>(in);
    result.config_.n_heads = read_value<std::uint32_t>(in);
    result.config_.n_kv_heads = read_value<std::uint32_t>(in);
    const auto merge_count = read_value<std::uint32_t>(in);
    result.config_.rope_theta = read_value<float>(in);
    const auto& c = result.config_;
    if (c.vocab_size < 260 || c.context_length == 0 || c.d_model == 0 || c.n_layers == 0 ||
        c.n_heads == 0 || c.n_kv_heads == 0 || c.n_heads % c.n_kv_heads != 0 ||
        c.d_model % c.n_heads != 0 || (c.d_model / c.n_heads) % 2 != 0 ||
        merge_count != c.vocab_size - 260 || !std::isfinite(c.rope_theta) || c.rope_theta <= 0.0F)
        throw std::runtime_error("invalid SIMBA model configuration");
    result.token_bytes_.resize(c.vocab_size);
    for (std::uint32_t b = 0; b < 256; ++b) result.token_bytes_[260 - 256 + b] = {static_cast<std::uint8_t>(b)};
    result.merges_.reserve(merge_count);
    for (std::uint32_t i = 0; i < merge_count; ++i) {
        const auto left = read_value<std::uint32_t>(in), right = read_value<std::uint32_t>(in);
        const auto id = 260 + i;
        if (left >= id || right >= id || result.token_bytes_[left].empty() || result.token_bytes_[right].empty())
            throw std::runtime_error("invalid SIMBA BPE merge reference");
        auto bytes = result.token_bytes_[left];
        bytes.insert(bytes.end(), result.token_bytes_[right].begin(), result.token_bytes_[right].end());
        result.token_bytes_[id] = std::move(bytes);
        result.merges_.emplace_back(left, right);
    }
    const auto tensor_count = read_value<std::uint32_t>(in);
    if (tensor_count == 0 || tensor_count > 10000) throw std::runtime_error("invalid SIMBA tensor count");
    for (std::uint32_t t = 0; t < tensor_count; ++t) {
        const auto name_len = read_value<std::uint16_t>(in);
        const auto name = read_string(in, name_len);
        const auto rank = read_value<std::uint8_t>(in);
        if (name.empty() || rank == 0 || rank > 8 || result.tensors_.count(name))
            throw std::runtime_error("invalid or duplicate SIMBA tensor metadata");
        Tensor tensor;
        for (std::uint8_t d = 0; d < rank; ++d) tensor.shape.push_back(read_value<std::uint32_t>(in));
        const auto elements = checked_elements(tensor.shape);
        const auto bytes = read_value<std::uint64_t>(in);
        if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float) || bytes != elements * sizeof(float))
            throw std::runtime_error("SIMBA tensor payload size mismatch");
        tensor.values.resize(elements);
        in.read(reinterpret_cast<char*>(tensor.values.data()), static_cast<std::streamsize>(bytes));
        if (!in) throw std::runtime_error("truncated SIMBA tensor payload");
        if (!std::all_of(tensor.values.begin(), tensor.values.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("SIMBA tensor contains non-finite values");
        result.tensors_.emplace(name, std::move(tensor));
    }
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("unexpected trailing data in SIMBA file");
    return result;
}

const Tensor& Runtime::tensor(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing SIMBA tensor: " + name);
    return it->second;
}

std::vector<std::uint32_t> Runtime::encode(const std::string& text) const {
    std::vector<std::uint32_t> ids;
    ids.reserve(text.size());
    for (const unsigned char byte : text) ids.push_back(4 + byte);
    for (std::size_t i = 0; i < merges_.size(); ++i) {
        const auto [left, right] = merges_[i];
        std::vector<std::uint32_t> next;
        for (std::size_t j = 0; j < ids.size();) {
            if (j + 1 < ids.size() && ids[j] == left && ids[j + 1] == right) {
                next.push_back(static_cast<std::uint32_t>(260 + i)); j += 2;
            } else next.push_back(ids[j++]);
        }
        ids = std::move(next);
    }
    return ids;
}

std::string Runtime::decode(const std::vector<std::uint32_t>& ids) const {
    std::string output;
    for (const auto id : ids) {
        if (id < 3) continue;
        if (id == 3) { output.append("\xEF\xBF\xBD", 3); continue; }
        if (id >= token_bytes_.size() || token_bytes_[id].empty()) throw std::runtime_error("token ID out of range");
        output.append(reinterpret_cast<const char*>(token_bytes_[id].data()), token_bytes_[id].size());
    }
    return output;
}

std::vector<float> Runtime::logits(const std::vector<std::uint32_t>& ids) const {
    const auto& c = config_;
    if (ids.empty() || ids.size() > c.context_length) throw std::runtime_error("prompt length outside model context");
    const std::size_t seq = ids.size(), dim = c.d_model, heads = c.n_heads;
    const std::size_t kv_heads = c.n_kv_heads, hd = dim / heads, hidden = 4 * dim;
    Matrix x(seq * dim);
    const auto& embedding = tensor("token_embedding.weight");
    if (embedding.shape != std::vector<std::uint32_t>{c.vocab_size, c.d_model}) throw std::runtime_error("embedding shape mismatch");
    for (std::size_t p = 0; p < seq; ++p) {
        if (ids[p] >= c.vocab_size) throw std::runtime_error("prompt token outside vocabulary");
        std::copy_n(embedding.values.begin() + static_cast<std::ptrdiff_t>(ids[p] * dim), dim, x.begin() + static_cast<std::ptrdiff_t>(p * dim));
    }
    for (std::size_t layer = 0; layer < c.n_layers; ++layer) {
        const std::string prefix = "blocks." + std::to_string(layer) + ".";
        Matrix residual = x, norm = x;
        rms_norm(norm, seq, dim, tensor(prefix + "attention_norm.weight"));
        Matrix q = linear(norm, seq, dim, tensor(prefix + "attention.q_proj.weight"), dim);
        Matrix k = linear(norm, seq, dim, tensor(prefix + "attention.k_proj.weight"), kv_heads * hd);
        Matrix v = linear(norm, seq, dim, tensor(prefix + "attention.v_proj.weight"), kv_heads * hd);
        apply_rope(q, seq, heads, hd, c.rope_theta);
        apply_rope(k, seq, kv_heads, hd, c.rope_theta);
        Matrix attended(seq * dim, 0.0F);
        const std::size_t repeat = heads / kv_heads;
        for (std::size_t pos = 0; pos < seq; ++pos)
            for (std::size_t h = 0; h < heads; ++h) {
                const std::size_t kh = h / repeat;
                std::vector<float> scores(pos + 1);
                float maximum = -std::numeric_limits<float>::infinity();
                for (std::size_t t = 0; t <= pos; ++t) {
                    float score = 0.0F;
                    for (std::size_t j = 0; j < hd; ++j)
                        score += q[(pos * heads + h) * hd + j] * k[(t * kv_heads + kh) * hd + j];
                    scores[t] = score / std::sqrt(static_cast<float>(hd)); maximum = std::max(maximum, scores[t]);
                }
                float denominator = 0.0F;
                for (auto& score : scores) { score = std::exp(score - maximum); denominator += score; }
                for (std::size_t t = 0; t <= pos; ++t)
                    for (std::size_t j = 0; j < hd; ++j)
                        attended[pos * dim + h * hd + j] += (scores[t] / denominator) * v[(t * kv_heads + kh) * hd + j];
            }
        x = linear(attended, seq, dim, tensor(prefix + "attention.out_proj.weight"), dim);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] += residual[i];
        residual = x; norm = x;
        rms_norm(norm, seq, dim, tensor(prefix + "feed_forward_norm.weight"));
        Matrix gate = linear(norm, seq, dim, tensor(prefix + "feed_forward.gate.weight"), hidden);
        Matrix up = linear(norm, seq, dim, tensor(prefix + "feed_forward.up.weight"), hidden);
        for (std::size_t i = 0; i < gate.size(); ++i) gate[i] = (gate[i] / (1.0F + std::exp(-gate[i]))) * up[i];
        Matrix down = linear(gate, seq, hidden, tensor(prefix + "feed_forward.down.weight"), dim);
        x.resize(down.size());
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = down[i] + residual[i];
    }
    rms_norm(x, seq, dim, tensor("final_norm.weight"));
    Matrix final = linear(x, seq, dim, tensor("output.weight"), c.vocab_size);
    return std::vector<float>(final.end() - static_cast<std::ptrdiff_t>(c.vocab_size), final.end());
}


std::vector<float> Runtime::logits_cached(const std::vector<std::uint32_t>& ids) const {
    if (ids.empty() || ids.size() > config_.context_length)
        throw std::runtime_error("prompt length outside model context");
    std::vector<LayerKVCache> caches(config_.n_layers);
    std::vector<float> scores;
    for (std::size_t position = 0; position < ids.size(); ++position)
        scores = forward_cached_token(ids[position], position, config_, tensors_, caches);
    return scores;
}

bool Runtime::generate_stream(const std::string& prompt, std::uint32_t max_new_tokens,
    const std::function<bool(const std::string&)>& on_text,
    const std::function<bool()>& should_stop, const SamplingConfig& sampling) const {
    if (!(sampling.temperature >= 0.0F) || !std::isfinite(sampling.temperature) ||
        !(sampling.top_p > 0.0F && sampling.top_p <= 1.0F))
        throw std::runtime_error("invalid sampling settings");
    std::mt19937_64 rng(sampling.seed);
    auto ids = encode(prompt);
    if (ids.empty()) ids.push_back(4 + static_cast<unsigned char>(' '));
    if (ids.size() > config_.context_length)
        ids.erase(ids.begin(), ids.end() - config_.context_length);

    std::vector<LayerKVCache> caches(config_.n_layers);
    std::vector<float> scores;
    for (std::size_t position = 0; position < ids.size(); ++position) {
        if (should_stop && should_stop()) return false;
        scores = forward_cached_token(ids[position], position, config_, tensors_, caches);
    }

    std::string pending;
    std::size_t emitted = 0;
    for (std::uint32_t n = 0; n < max_new_tokens; ++n) {
        if (should_stop && should_stop()) return false;
        const auto best = select_token(scores, sampling, rng);
        ids.push_back(best);
        if (best == 2) break;
        if (best == 3) {
            pending.append("\xEF\xBF\xBD", 3);
        } else if (best >= 4 && best < token_bytes_.size()) {
            pending.append(reinterpret_cast<const char*>(token_bytes_[best].data()), token_bytes_[best].size());
        }
        const std::size_t complete = utf8_complete_prefix(pending);
        if (complete > emitted) {
            const std::string chunk = utf8_replace_invalid(pending.substr(emitted, complete - emitted));
            if (!chunk.empty() && on_text && !on_text(chunk)) return false;
            emitted = complete;
        }
        if (n + 1 == max_new_tokens) break;

        const std::size_t cached_tokens = caches.front().keys.size() /
            (static_cast<std::size_t>(config_.n_kv_heads) *
             (config_.d_model / config_.n_heads));
        if (cached_tokens >= config_.context_length) {
            ids.erase(ids.begin(), ids.end() - config_.context_length);
            caches.assign(config_.n_layers, LayerKVCache{});
            for (std::size_t position = 0; position < ids.size(); ++position) {
                if (should_stop && should_stop()) return false;
                scores = forward_cached_token(ids[position], position, config_, tensors_, caches);
            }
        } else {
            scores = forward_cached_token(best, cached_tokens, config_, tensors_, caches);
        }
    }
    if (emitted < pending.size()) {
        const std::string tail = utf8_replace_invalid(pending.substr(emitted));
        if (!tail.empty() && on_text && !on_text(tail)) return false;
    }
    return !(should_stop && should_stop());
}

std::string Runtime::generate(const std::string& prompt, std::uint32_t max_new_tokens) const {
    auto ids = encode(prompt);
    if (ids.empty()) ids.push_back(4 + static_cast<unsigned char>(' '));
    if (max_new_tokens == 0) return utf8_replace_invalid(decode(ids));
    if (ids.size() > config_.context_length)
        ids.erase(ids.begin(), ids.end() - config_.context_length);

    std::vector<LayerKVCache> caches(config_.n_layers);
    std::vector<float> scores;
    for (std::size_t position = 0; position < ids.size(); ++position)
        scores = forward_cached_token(ids[position], position, config_, tensors_, caches);

    for (std::uint32_t n = 0; n < max_new_tokens; ++n) {
        const auto best = static_cast<std::uint32_t>(
            std::distance(scores.begin(), std::max_element(scores.begin(), scores.end())));
        ids.push_back(best);
        if (best == 2) break;
        if (n + 1 == max_new_tokens) break;

        const std::size_t cached_tokens = caches.front().keys.size() /
            (static_cast<std::size_t>(config_.n_kv_heads) *
             (config_.d_model / config_.n_heads));
        if (cached_tokens >= config_.context_length) {
            ids.erase(ids.begin(), ids.end() - config_.context_length);
            caches.assign(config_.n_layers, LayerKVCache{});
            for (std::size_t position = 0; position < ids.size(); ++position)
                scores = forward_cached_token(ids[position], position, config_, tensors_, caches);
        } else {
            scores = forward_cached_token(best, cached_tokens, config_, tensors_, caches);
        }
    }
    return utf8_replace_invalid(decode(ids));
}

}  // namespace simba
