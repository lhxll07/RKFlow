#ifndef RK3588_GGML_NODE_PROFILE_H
#define RK3588_GGML_NODE_PROFILE_H

#include "ggml-backend.h"
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>

class GgmlNodeProfile {
    using ProfileClock = std::chrono::steady_clock;
    struct Entry {
        std::string phase;
        std::string name;
        std::string op;
        std::string input_type;
        std::string buffer;
        std::array<int64_t, GGML_MAX_DIMS> shape{};
        std::array<int64_t, GGML_MAX_DIMS> input_shape{};
        uint64_t calls = 0;
        double total_us = 0;
        double max_us = 0;
    };
    std::map<std::string, Entry> entries_;
    ProfileClock::time_point started_;
    std::string phase_ = "initialization";
    bool warmup_ = true;

    static std::string quote(const std::string &value) {
        std::ostringstream output;
        output << '"';
        for (unsigned char character : value) {
            if (character == '"' || character == '\\') {
                output << '\\' << character;
            } else if (character < 0x20) {
                output << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<unsigned>(character) << std::dec;
            } else {
                output << character;
            }
        }
        output << '"';
        return output.str();
    }

    static void write_shape(std::ostream &output,
                            const std::array<int64_t, GGML_MAX_DIMS> &shape) {
        output << '[';
        for (size_t dimension = 0; dimension < shape.size(); ++dimension) {
            if (dimension) output << ',';
            output << shape[dimension];
        }
        output << ']';
    }

public:
    void begin(const char *phase, bool warmup) {
        phase_ = phase;
        warmup_ = warmup;
    }

    static bool callback(ggml_tensor *tensor, bool ask, void *user_data) {
        auto &profile = *static_cast<GgmlNodeProfile *>(user_data);
        if (ask) {
            profile.started_ = ProfileClock::now();
            return true;
        }
        const double elapsed_us = std::chrono::duration<double, std::micro>(
            ProfileClock::now() - profile.started_).count();
        if (profile.warmup_) return true;
        Entry entry;
        entry.phase = profile.phase_;
        entry.name = tensor->name;
        entry.op = ggml_op_desc(tensor);
        entry.input_type = tensor->src[0] ? ggml_type_name(tensor->src[0]->type) : "none";
        entry.buffer = tensor->buffer ? ggml_backend_buffer_name(tensor->buffer) : "none";
        std::ostringstream key;
        key << entry.phase << '\n' << entry.name << '\n' << entry.op
            << '\n' << entry.input_type << '\n' << entry.buffer;
        for (size_t dimension = 0; dimension < entry.shape.size(); ++dimension) {
            entry.shape[dimension] = tensor->ne[dimension];
            entry.input_shape[dimension] = tensor->src[0] ? tensor->src[0]->ne[dimension] : 0;
            key << '\n' << entry.shape[dimension] << ':' << entry.input_shape[dimension];
        }
        auto inserted = profile.entries_.emplace(key.str(), std::move(entry));
        auto &statistics = inserted.first->second;
        ++statistics.calls;
        statistics.total_us += elapsed_us;
        if (elapsed_us > statistics.max_us) statistics.max_us = elapsed_us;
        return true;
    }

    bool write(const char *path) const {
        std::ofstream output(path);
        if (!output) return false;
        output << "{\"diagnostic_only\":true,\"per_node_synchronization\":true,"
                  "\"warmups_excluded\":true,\"nodes\":[\n";
        bool first = true;
        for (const auto &item : entries_) {
            const auto &entry = item.second;
            if (!first) output << ",\n";
            first = false;
            output << "{\"phase\":" << quote(entry.phase)
                   << ",\"name\":" << quote(entry.name)
                   << ",\"op\":" << quote(entry.op)
                   << ",\"input_type\":" << quote(entry.input_type)
                   << ",\"buffer\":" << quote(entry.buffer)
                   << ",\"shape\":";
            write_shape(output, entry.shape);
            output << ",\"input_shape\":";
            write_shape(output, entry.input_shape);
            output << ",\"calls\":" << entry.calls
                   << ",\"total_us\":" << entry.total_us
                   << ",\"max_us\":" << entry.max_us << '}';
        }
        output << "\n]}\n";
        output.close();
        return static_cast<bool>(output);
    }
};

#endif
