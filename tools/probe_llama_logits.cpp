#include "llama.h"
#include "ggml-backend.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::map<std::string, std::vector<llama_token>> load_tokens(const char * path) {
    std::ifstream source(path);
    if (!source) {
        throw std::runtime_error("cannot open token corpus");
    }
    std::map<std::string, std::vector<llama_token>> result;
    std::string line;
    while (std::getline(source, line)) {
        auto separator = line.find('\t');
        if (separator == std::string::npos) {
            throw std::runtime_error("missing corpus separator");
        }
        std::string name = line.substr(0, separator);
        if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
                                std::string::npos || result.count(name)) {
            throw std::runtime_error("invalid or duplicate case name");
        }
        std::istringstream tokens(line.substr(separator + 1));
        std::string token;
        auto & ids = result[name];
        while (std::getline(tokens, token, ',')) {
            char * end = nullptr;
            long value = std::strtol(token.c_str(), &end, 10);
            if (token.empty() || *end || value < 0 || value > std::numeric_limits<llama_token>::max()) {
                throw std::runtime_error("invalid token ID");
            }
            ids.push_back(static_cast<llama_token>(value));
        }
        if (ids.empty()) {
            throw std::runtime_error("empty case");
        }
    }
    if (result.empty()) {
        throw std::runtime_error("empty corpus");
    }
    return result;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 6) {
            throw std::runtime_error("usage: probe_llama_logits MODEL CASES FORCED_TOKENS OUTPUT_DIR GPU_LAYERS");
        }
        auto cases = load_tokens(argv[2]);
        auto forced = load_tokens(argv[3]);
        if (cases.size() != forced.size()) {
            throw std::runtime_error("corpus case counts differ");
        }
        ggml_backend_load_all_from_path(std::getenv("LLAMA_BENCH_BACKEND_DIR"));
        llama_backend_init();
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = std::atoi(argv[5]);
        auto * model = llama_model_load_from_file(argv[1], model_params);
        if (!model) {
            throw std::runtime_error("model load");
        }
        auto params = llama_context_default_params();
        params.n_ctx = 1152;
        params.n_batch = 1152;
        params.n_ubatch = 128;
        params.n_threads = 4;
        params.n_threads_batch = 4;
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        auto * context = llama_init_from_model(model, params);
        if (!context) {
            throw std::runtime_error("context initialization");
        }
        int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model));
        std::cout << "LLAMA_BENCH_DIAGNOSTIC={\"teacher_forced_logits\":true,\"timing_not_comparable\":true}\n";
        for (auto & [name, prompt] : cases) {
            const auto & decode = forced.at(name);
            if (prompt.size() + decode.size() > 1152) {
                throw std::runtime_error("context overflow");
            }
            for (const auto * ids : std::array<const std::vector<llama_token> *, 2>{&prompt, &decode}) {
                for (auto token : *ids) {
                    if (token >= vocabulary) {
                        throw std::runtime_error("token outside vocabulary");
                    }
                }
            }
            llama_memory_clear(llama_get_memory(context), true);
            auto batch = llama_batch_get_one(prompt.data(), prompt.size());
            if (llama_decode(context, batch)) {
                throw std::runtime_error("prefill failed");
            }
            std::ofstream output(std::string(argv[4]) + "/" + name + ".f32", std::ios::binary);
            if (!output) {
                throw std::runtime_error("logits output open");
            }
            std::cout << "LLAMA_LOGITS_CASE={\"case\":\"" << name << "\",\"vocab\":" << vocabulary
                      << ",\"steps\":" << decode.size() << ",\"predictions\":[";
            for (size_t step = 0; step < decode.size(); ++step) {
                llama_synchronize(context);
                const float * logits = llama_get_logits_ith(context, -1);
                if (!logits) {
                    throw std::runtime_error("missing logits");
                }
                int selected = 0;
                for (int token = 0; token < vocabulary; ++token) {
                    if (!std::isfinite(logits[token])) {
                        throw std::runtime_error("non-finite logits");
                    }
                    if (logits[token] > logits[selected]) {
                        selected = token;
                    }
                }
                output.write(reinterpret_cast<const char *>(logits), vocabulary * sizeof(float));
                if (!output) {
                    throw std::runtime_error("logits output write");
                }
                if (step) std::cout << ',';
                std::cout << selected;
                if (step + 1 < decode.size()) {
                    llama_token next = decode[step];
                    auto next_batch = llama_batch_get_one(&next, 1);
                    if (llama_decode(context, next_batch)) {
                        throw std::runtime_error("forced decode failed");
                    }
                }
            }
            std::cout << "]}\n" << std::flush;
        }
        llama_free(context);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "probe_llama_logits: " << error.what() << '\n';
        return 1;
    }
}
