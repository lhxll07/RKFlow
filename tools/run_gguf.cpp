#include "llama.h"
#include "rk3588/ggml-rknpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string model, prompt, prompt_file, prompt_tokens_file, report, logits_file;
    std::string backend = "cpu";
    std::filesystem::path libraries = std::filesystem::read_symlink("/proc/self/exe").parent_path() / "lib";
    int context = 512, batch = 64, threads = 4, predict = 64;
    int npu_cache_mib = 256;
    bool raw = false, require_npu = false, ignore_eos = false, warmup = false, npu_decode = false, npu_w8a8 = false;
};

std::string json_string(const std::string & text) {
    std::ostringstream output;
    output << '"';
    constexpr char digits[] = "0123456789abcdef";
    for (unsigned char value : text) {
        if (value == '"' || value == '\\') {
            output << '\\' << value;
        } else if (value < 32) {
            output << "\\u00" << digits[value >> 4] << digits[value & 15];
        } else {
            output << value;
        }
    }
    output << '"';
    return output.str();
}

int positive(const std::string & value, int maximum) {
    size_t consumed = 0;
    const long parsed = std::stol(value, &consumed);
    if (consumed != value.size() || parsed < 1 || parsed > maximum) {
        throw std::invalid_argument("Invalid positive argument: " + value);
    }
    return static_cast<int>(parsed);
}

void usage() {
    std::cout << "rk3588-run --model MODEL.gguf (--prompt TEXT | --prompt-file FILE | --prompt-tokens FILE)\n"
                 "  --backend cpu|npu       CPU default; npu explicitly enables experimental FP16 conversion\n"
                 "  --lib-dir DIR           Matching llama/ggml modules, default: executable-directory/lib\n"
                 "  --ctx-size N --batch N --threads N --predict N\n"
                 "  --raw                   Skip the model's chat template\n"
                 "  --prompt-tokens FILE    Read whitespace-separated token IDs without formatting/tokenization\n"
                 "  --ignore-eos            Generate exactly --predict tokens for benchmarks\n"
                 "  --warmup                Run the configured workload once, clear state, then measure retained NPU plans\n"
                 "  --npu-cache-mib N       Resident NPU plan budget in MiB, default: 256\n"
                 "  --npu-decode            Also offload eligible single-token Matmul; requires --backend npu\n"
                 "  --npu-w8a8              Explicit dynamic INT8 operands / INT32 NPU accumulation; requires --backend npu\n"
                 "  --require-npu           Fail unless actual generation/prefill submits NPU work\n"
                 "  --report FILE           Write JSON execution evidence\n"
                 "  --logits-file FILE      Save last-prefill FP32 logits for numeric comparison\n";
}

Options options(int argc, char ** argv) {
    Options result;
    for (int index = 1; index < argc; ++index) {
        const std::string name(argv[index]);
        if (name == "--raw") {
            result.raw = true;
        } else if (name == "--require-npu") {
            result.require_npu = true;
        } else if (name == "--ignore-eos") {
            result.ignore_eos = true;
        } else if (name == "--warmup") {
            result.warmup = true;
        } else if (name == "--npu-decode") {
            result.npu_decode = true;
        } else if (name == "--npu-w8a8") {
            result.npu_w8a8 = true;
        } else {
            if (++index >= argc) {
                throw std::invalid_argument("Missing value for " + name);
            }
            const std::string value(argv[index]);
            if (name == "--model") result.model = value;
            else if (name == "--prompt") result.prompt = value;
            else if (name == "--prompt-file") result.prompt_file = value;
            else if (name == "--prompt-tokens") result.prompt_tokens_file = value;
            else if (name == "--backend") result.backend = value;
            else if (name == "--lib-dir") result.libraries = value;
            else if (name == "--report") result.report = value;
            else if (name == "--logits-file") result.logits_file = value;
            else if (name == "--ctx-size") result.context = positive(value, 1048576);
            else if (name == "--batch") result.batch = positive(value, 2048);
            else if (name == "--threads") result.threads = positive(value, 8);
            else if (name == "--predict") result.predict = positive(value, 1048576);
            else if (name == "--npu-cache-mib") result.npu_cache_mib = positive(value, 16384);
            else throw std::invalid_argument("Unknown option: " + name);
        }
    }
    const int prompt_sources = !result.prompt.empty() + !result.prompt_file.empty() + !result.prompt_tokens_file.empty();
    if (result.model.empty() || prompt_sources != 1 ||
        (result.backend != "cpu" && result.backend != "npu") ||
        (result.npu_decode && result.backend != "npu") ||
        (result.npu_w8a8 && result.backend != "npu") ||
        (result.require_npu && result.backend != "npu") || result.batch > result.context) {
        throw std::invalid_argument("Supply a model, exactly one prompt source, and valid backend/context options; see --help");
    }
    if (!result.prompt_file.empty()) {
        std::ifstream input(result.prompt_file, std::ios::binary);
        if (!input) throw std::runtime_error("Cannot open prompt file");
        result.prompt.assign(std::istreambuf_iterator<char>(input), {});
    }
    if (result.prompt_tokens_file.empty() && (result.prompt.empty() || result.prompt.size() > 16 * 1024 * 1024)) {
        throw std::invalid_argument("Prompt must contain 1..16 MiB of text");
    }
    return result;
}

std::string format_prompt(const Options & config, const llama_model * model) {
    const char * chat_template = llama_model_chat_template(model, nullptr);
    if (config.raw || !chat_template) return config.prompt;
    const llama_chat_message message{"user", config.prompt.c_str()};
    std::vector<char> buffer(config.prompt.size() * 2 + 4096);
    int length = llama_chat_apply_template(chat_template, &message, 1, true, buffer.data(), buffer.size());
    if (length > static_cast<int>(buffer.size())) {
        buffer.resize(length);
        length = llama_chat_apply_template(chat_template, &message, 1, true, buffer.data(), buffer.size());
    }
    if (length < 0 || length > static_cast<int>(buffer.size())) {
        throw std::runtime_error("Upstream cannot apply this chat template; provide an explicitly formatted prompt with --raw");
    }
    return std::string(buffer.data(), length);
}

std::vector<llama_token> tokenize(const llama_vocab * vocabulary, const std::string & prompt) {
    int count = llama_tokenize(vocabulary, prompt.data(), prompt.size(), nullptr, 0, true, true);
    if (count == std::numeric_limits<int32_t>::min()) throw std::runtime_error("Tokenizer overflow");
    std::vector<llama_token> tokens(static_cast<size_t>(std::abs(count)));
    count = llama_tokenize(vocabulary, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, true);
    if (count <= 0) throw std::runtime_error("Tokenization failed");
    tokens.resize(count);
    return tokens;
}

std::vector<llama_token> read_tokens(const Options & config, const llama_vocab * vocabulary) {
    std::ifstream input(config.prompt_tokens_file);
    if (!input) throw std::runtime_error("Cannot open prompt token file");
    std::vector<llama_token> tokens;
    std::string value;
    while (input >> value) {
        size_t consumed = 0;
        const long token = std::stol(value, &consumed);
        if (consumed != value.size() || token < 0 || token >= llama_vocab_n_tokens(vocabulary) ||
            tokens.size() >= static_cast<size_t>(config.context)) {
            throw std::invalid_argument("Prompt token ID is out of vocabulary/context range");
        }
        tokens.push_back(static_cast<llama_token>(token));
    }
    if (tokens.empty() || !input.eof()) throw std::invalid_argument("Prompt token file must contain token IDs");
    return tokens;
}

std::string piece(const llama_vocab * vocabulary, llama_token token) {
    std::vector<char> buffer(64);
    int size = llama_token_to_piece(vocabulary, token, buffer.data(), buffer.size(), 0, true);
    if (size < 0) {
        buffer.resize(-size);
        size = llama_token_to_piece(vocabulary, token, buffer.data(), buffer.size(), 0, true);
    }
    if (size < 0) throw std::runtime_error("Token decoding failed");
    return std::string(buffer.data(), size);
}

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void decode(llama_context * context, llama_token * tokens, size_t count) {
    auto batch = llama_batch_get_one(tokens, count);
    if (llama_decode(context, batch) != 0) {
        throw std::runtime_error("llama_decode failed; the context is not retried");
    }
}

const float * logits(llama_context * context, int count) {
    const float * values = llama_get_logits_ith(context, -1);
    if (!values) throw std::runtime_error("No output logits");
    bool finite = false;
    for (int index = 0; index < count; ++index) {
        if (std::isnan(values[index]) || values[index] == std::numeric_limits<float>::infinity()) {
            throw std::runtime_error("Invalid model logits");
        }
        finite |= std::isfinite(values[index]);
    }
    if (!finite) throw std::runtime_error("No finite model logits");
    return values;
}

void array(std::ostream & output, const std::vector<llama_token> & tokens) {
    output << '[';
    for (size_t index = 0; index < tokens.size(); ++index) {
        if (index) output << ',';
        output << tokens[index];
    }
    output << ']';
}

void profile_json(std::ostream & output, const rk3588_npu_profile & before, const rk3588_npu_profile & after) {
    constexpr double to_ms = 1e-6;
    output << "{\"weight_uploads\":" << after.weight_uploads - before.weight_uploads
           << ",\"weight_reuses\":" << after.weight_reuses - before.weight_reuses
           << ",\"timing_ms\":{\"plan_create\":" << (after.plan_create_ns - before.plan_create_ns) * to_ms
           << ",\"weight_convert\":" << (after.weight_convert_ns - before.weight_convert_ns) * to_ms
           << ",\"weight_pack\":" << (after.weight_pack_ns - before.weight_pack_ns) * to_ms
           << ",\"buffer_alloc\":" << (after.buffer_alloc_ns - before.buffer_alloc_ns) * to_ms
           << ",\"command_build\":" << (after.command_build_ns - before.command_build_ns) * to_ms
           << ",\"input_convert\":" << (after.input_convert_ns - before.input_convert_ns) * to_ms
           << ",\"input_pack\":" << (after.input_pack_ns - before.input_pack_ns) * to_ms
           << ",\"submit_wait\":" << (after.submit_wait_ns - before.submit_wait_ns) * to_ms
           << ",\"hardware\":" << (after.hardware_ns - before.hardware_ns) * to_ms
           << ",\"output_merge\":" << (after.output_merge_ns - before.output_merge_ns) * to_ms << "}}";
}

void run(const Options & config) {
    ggml_backend_reg_t npu_registration = nullptr;
    rk3588_npu_global_stats_fn counters = nullptr;
    rk3588_npu_global_profile_fn profile = nullptr;
    if (config.backend == "npu") {
        if (setenv("OMP_WAIT_POLICY", "ACTIVE", 0) != 0) throw std::runtime_error("Cannot set CPU wait policy");
        if (setenv("RK3588_NPU_FP16", "1", 1) != 0) throw std::runtime_error("Cannot set NPU precision mode");
        if (setenv("RK3588_NPU_W8A8", config.npu_w8a8 ? "1" : "0", 1) != 0) {
            throw std::runtime_error("Cannot set NPU integer mode");
        }
        if (setenv("RK3588_NPU_CACHE_MIB", std::to_string(config.npu_cache_mib).c_str(), 1) != 0) {
            throw std::runtime_error("Cannot set NPU cache capacity");
        }
        if (setenv("RK3588_NPU_DECODE", config.npu_decode ? "1" : "0", 1) != 0) {
            throw std::runtime_error("Cannot set NPU decode policy");
        }
        npu_registration = ggml_backend_load((config.libraries / "libggml-rknpu.so").c_str());
        if (!npu_registration || ggml_backend_reg_dev_count(npu_registration) == 0) {
            throw std::runtime_error("Requested NPU backend is unavailable; use --backend cpu explicitly");
        }
        counters = reinterpret_cast<rk3588_npu_global_stats_fn>(
            ggml_backend_reg_get_proc_address(npu_registration, "rk3588_npu_global_stats"));
        profile = reinterpret_cast<rk3588_npu_global_profile_fn>(
            ggml_backend_reg_get_proc_address(npu_registration, "rk3588_npu_global_profile"));
        if (!counters || !profile) throw std::runtime_error("NPU module does not expose execution counters and timing profile");
        std::cerr << "NPU mode: " << (config.npu_w8a8 ? "dynamic W8A8 conversion" : "explicit FP16 conversion") << "; decode Matmul: "
                  << (config.npu_decode ? "NPU eligible" : "CPU") << ".\n";
    }
    ggml_backend_load_all_from_path(config.libraries.c_str());
    if (!ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) throw std::runtime_error("Matching CPU backend is unavailable");
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    const auto load_start = Clock::now();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(config.model.c_str(), model_params), llama_model_free);
    if (!model) throw std::runtime_error("GGUF loading failed; architecture/quantization support is bounded by pinned llama.cpp");
    const auto * vocabulary = llama_model_get_vocab(model.get());
    auto prompt = config.prompt_tokens_file.empty() ? tokenize(vocabulary, format_prompt(config, model.get()))
                                                   : read_tokens(config, vocabulary);
    if (prompt.size() + config.predict > static_cast<size_t>(config.context)) {
        throw std::invalid_argument("Prompt plus requested output exceeds --ctx-size; no truncation is performed");
    }
    auto context_params = llama_context_default_params();
    context_params.n_ctx = config.context;
    context_params.n_batch = config.batch;
    context_params.n_ubatch = config.batch;
    context_params.n_threads = config.threads;
    context_params.n_threads_batch = config.threads;
    context_params.n_seq_max = 1;
    context_params.no_perf = false;
    context_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model.get(), context_params), llama_free);
    if (!context) throw std::runtime_error("Context creation failed");
    const double load_ms = milliseconds(load_start);
    std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(llama_sampler_init_greedy(), llama_sampler_free);
    if (!sampler) throw std::runtime_error("Sampler creation failed");
    const auto before_warmup_profile = profile ? profile() : rk3588_npu_profile{};
    double warmup_ms = 0;
    if (config.warmup) {
        const auto warmup_start = Clock::now();
        for (size_t offset = 0; offset < prompt.size(); offset += config.batch) {
            decode(context.get(), prompt.data() + offset, std::min(size_t(config.batch), prompt.size() - offset));
        }
        for (int iteration = 0; iteration + 1 < config.predict; ++iteration) {
            llama_token token = llama_sampler_sample(sampler.get(), context.get(), -1);
            if (!config.ignore_eos && llama_vocab_is_eog(vocabulary, token)) break;
            decode(context.get(), &token, 1);
        }
        llama_synchronize(context.get());
        warmup_ms = milliseconds(warmup_start);
        llama_memory_clear(llama_get_memory(context.get()), true);
        llama_sampler_reset(sampler.get());
    }
    const auto initial = counters ? counters() : rk3588_npu_stats{};
    const auto initial_profile = profile ? profile() : rk3588_npu_profile{};
    const auto prefill_start = Clock::now();
    for (size_t offset = 0; offset < prompt.size(); offset += config.batch) {
        decode(context.get(), prompt.data() + offset, std::min(size_t(config.batch), prompt.size() - offset));
    }
    llama_synchronize(context.get());
    const double prefill_ms = milliseconds(prefill_start);
    const auto after_prefill = counters ? counters() : rk3588_npu_stats{};
    const auto prefill_profile = profile ? profile() : rk3588_npu_profile{};
    const int vocabulary_size = llama_vocab_n_tokens(vocabulary);
    const float * first_logits = logits(context.get(), vocabulary_size);
    std::vector<float> saved_logits;
    if (!config.logits_file.empty()) saved_logits.assign(first_logits, first_logits + vocabulary_size);
    const auto decode_start = Clock::now();
    std::vector<llama_token> generated;
    std::string text;
    std::string stop_reason = "length";
    double ttft_ms = 0, first_token_ms = 0, last_token_ms = 0;
    size_t decode_steps = 0;
    for (int iteration = 0; iteration < config.predict; ++iteration) {
        logits(context.get(), vocabulary_size);
        const llama_token token = llama_sampler_sample(sampler.get(), context.get(), -1);
        if (!config.ignore_eos && llama_vocab_is_eog(vocabulary, token)) {
            stop_reason = "eog";
            break;
        }
        generated.push_back(token);
        last_token_ms = milliseconds(prefill_start);
        if (generated.size() == 1) {
            ttft_ms = last_token_ms;
            first_token_ms = last_token_ms;
        }
        const auto fragment = piece(vocabulary, token);
        text += fragment;
        std::cout << fragment << std::flush;
        if (iteration + 1 < config.predict) {
            decode(context.get(), &generated.back(), 1);
            ++decode_steps;
        }
    }
    llama_synchronize(context.get());
    const double decode_ms = milliseconds(decode_start);
    const auto final = counters ? counters() : rk3588_npu_stats{};
    const auto final_profile = profile ? profile() : rk3588_npu_profile{};
    std::cout << '\n';
    if (!config.logits_file.empty()) {
        std::ofstream output(config.logits_file, std::ios::binary);
        output.write(reinterpret_cast<const char *>(saved_logits.data()), saved_logits.size() * sizeof(float));
        if (!output) throw std::runtime_error("Cannot save logits file");
    }
    if (config.require_npu && final.submissions == initial.submissions) {
        throw std::runtime_error("No actual NPU submissions; the model/prompt used CPU fallback only");
    }
    std::ostringstream report;
    report << "{\"valid\":true,\"model\":" << json_string(config.model) << ",\"backend_requested\":" << json_string(config.backend)
           << ",\"execution\":" << json_string(final.submissions > initial.submissions ? "cpu+npu" : "cpu")
           << ",\"precision_mode\":" << json_string(config.backend == "npu" ?
               (config.npu_w8a8 ? "dynamic-w8a8-offload" : "explicit-fp16-offload") : "upstream-cpu")
           << ",\"prompt_tokens\":" << prompt.size() << ",\"output_tokens\":" << generated.size()
           << ",\"stop_reason\":" << json_string(stop_reason) << ",\"load_ms\":" << load_ms
           << ",\"warmup_ms\":" << warmup_ms << ",\"ignore_eos\":" << (config.ignore_eos ? "true" : "false")
           << ",\"prefill_ms\":" << prefill_ms << ",\"decode_ms\":" << decode_ms
           << ",\"ttft_ms\":" << ttft_ms << ",\"decode_steps\":" << decode_steps
           << ",\"decode_events_ms\":" << last_token_ms - first_token_ms
           << ",\"decode_tps\":" << (generated.size() > 1 ? (generated.size() - 1) * 1000.0 / (last_token_ms - first_token_ms) : 0.0)
           << ",\"vocab_size\":" << vocabulary_size
           << ",\"npu_prefill_submissions\":" << after_prefill.submissions - initial.submissions
           << ",\"npu_decode_submissions\":" << final.submissions - after_prefill.submissions
           << ",\"npu_tasks\":" << final.tasks - initial.tasks
           << ",\"npu_quantized_submissions\":" << final.quantized_submissions - initial.quantized_submissions
           << ",\"npu_int8_submissions\":" << (config.npu_w8a8 ? final.submissions - initial.submissions : 0)
           << ",\"cache_hits\":" << final.cache_hits - initial.cache_hits
           << ",\"cache_misses\":" << final.cache_misses - initial.cache_misses
           << ",\"resident_plan_bytes\":" << final.resident_bytes
           << ",\"npu_cache_mib\":" << (config.backend == "npu" ? config.npu_cache_mib : 0)
           << ",\"npu_decode_enabled\":" << (config.npu_decode ? "true" : "false")
           << ",\"npu_w8a8_enabled\":" << (config.npu_w8a8 ? "true" : "false")
           << ",\"openmp_wait_policy\":" << json_string(std::getenv("OMP_WAIT_POLICY") ? std::getenv("OMP_WAIT_POLICY") : "runtime-default")
           << ",\"openmp_spin_count\":" << json_string(std::getenv("GOMP_SPINCOUNT") ? std::getenv("GOMP_SPINCOUNT") : "runtime-default")
           << ",\"npu_profile\":{\"warmup\":";
    profile_json(report, before_warmup_profile, initial_profile);
    report << ",\"prefill\":";
    profile_json(report, initial_profile, prefill_profile);
    report << ",\"decode\":";
    profile_json(report, prefill_profile, final_profile);
    report << "},\"prompt_token_ids\":";
    array(report, prompt);
    report << ",\"output_token_ids\":";
    array(report, generated);
    report << ",\"text\":" << json_string(text) << '}';
    if (!config.report.empty()) {
        std::ofstream output(config.report);
        output << report.str() << '\n';
        if (!output) throw std::runtime_error("Cannot write execution report");
    }
    std::cerr << "RK3588_RUN=" << report.str() << '\n';
}

}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        usage();
        return 0;
    }
    try {
        run(options(argc, argv));
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "rk3588-run: " << error.what() << '\n';
        llama_backend_free();
        return 1;
    }
}
