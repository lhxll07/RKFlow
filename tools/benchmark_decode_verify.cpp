#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;
using Corpus = std::map<std::string, Tokens>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;

static double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

static int integer(const std::string & text, int minimum, int maximum) {
    errno = 0;
    char * end = nullptr;
    long value = std::strtol(text.c_str(), &end, 10);
    if (errno || text.empty() || *end || value < minimum || value > maximum) {
        throw std::runtime_error("invalid integer: " + text);
    }
    return static_cast<int>(value);
}

static Corpus load_corpus(const std::filesystem::path & path) {
    std::ifstream source(path);
    if (!source) {
        throw std::runtime_error("cannot open corpus: " + path.string());
    }
    Corpus result;
    std::string line;
    while (std::getline(source, line)) {
        auto separator = line.find('\t');
        if (separator == std::string::npos) {
            throw std::runtime_error("missing corpus separator");
        }
        std::string name = line.substr(0, separator);
        if (name.empty() || result.count(name) ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
                std::string::npos) {
            throw std::runtime_error("invalid or duplicate case name");
        }
        std::istringstream stream(line.substr(separator + 1));
        std::string token;
        auto & ids = result[name];
        while (std::getline(stream, token, ',')) {
            ids.push_back(integer(token, 0, std::numeric_limits<llama_token>::max()));
        }
        if (ids.empty() || line.back() == ',') {
            throw std::runtime_error("empty token in corpus");
        }
    }
    if (result.empty()) {
        throw std::runtime_error("empty corpus");
    }
    return result;
}

static void write_corpus(const std::filesystem::path & path, const Corpus & corpus) {
    std::ofstream output(path);
    for (const auto & [name, tokens] : corpus) {
        output << name << '\t';
        for (size_t index = 0; index < tokens.size(); ++index) {
            output << (index ? "," : "") << tokens[index];
        }
        output << '\n';
    }
    if (!output) {
        throw std::runtime_error("corpus write failed");
    }
}

struct Batch {
    llama_batch value = llama_batch_init(8, 0, 1);

    ~Batch() {
        llama_batch_free(value);
    }

    void fill(const Tokens & tokens, int offset, int count, int position) {
        value.n_tokens = count;
        for (int index = 0; index < count; ++index) {
            value.token[index] = tokens.at(offset + index);
            value.pos[index] = position + index;
            value.n_seq_id[index] = 1;
            value.seq_id[index][0] = 0;
            value.logits[index] = true;
        }
    }
};

static void decode(llama_context * context, llama_batch batch) {
    if (llama_decode(context, batch)) {
        throw std::runtime_error("llama_decode failed");
    }
    llama_synchronize(context);
}

static void prefill(llama_context * context, const Tokens & prompt) {
    llama_memory_clear(llama_get_memory(context), true);
    auto tokens = prompt;
    decode(context, llama_batch_get_one(tokens.data(), static_cast<int>(tokens.size())));
}

static const float * logits_at(llama_context * context, int index) {
    auto * logits = llama_get_logits_ith(context, index);
    if (!logits) {
        throw std::runtime_error("missing position logits");
    }
    return logits;
}

static llama_token greedy(const float * logits, int vocabulary) {
    return static_cast<llama_token>(std::max_element(logits, logits + vocabulary) - logits);
}

static Context make_context(llama_model * model, int snapshots) {
    auto params = llama_context_default_params();
    params.n_ctx = 1152;
    params.n_batch = 1152;
    params.n_ubatch = 128;
    params.n_seq_max = 1;
    params.n_rs_seq = snapshots;
    params.n_outputs_max = 8;
    params.n_outputs_max_per_seq = 8;
    params.n_threads = 4;
    params.n_threads_batch = 4;
    params.no_perf = true;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    Context context(llama_init_from_model(model, params), llama_free);
    if (!context) {
        throw std::runtime_error("context initialization failed");
    }
    if ((llama_model_is_recurrent(model) || llama_model_is_hybrid(model)) &&
        llama_n_rs_seq(context.get()) != static_cast<uint32_t>(snapshots)) {
        throw std::runtime_error("model does not support requested recurrent snapshots");
    }
    return context;
}

struct Difference {
    size_t values = 0;
    size_t changed = 0;
    int greedy_mismatches = 0;
    double max_abs = 0;
    double square_sum = 0;

    void add(const float * actual, const float * reference, int vocabulary) {
        greedy_mismatches += greedy(actual, vocabulary) != greedy(reference, vocabulary);
        for (int token = 0; token < vocabulary; ++token) {
            if (!std::isfinite(actual[token]) || !std::isfinite(reference[token])) {
                throw std::runtime_error("non-finite logits");
            }
            changed += std::memcmp(actual + token, reference + token, sizeof(float)) != 0;
            double difference = static_cast<double>(actual[token]) - reference[token];
            max_abs = std::max(max_abs, std::abs(difference));
            square_sum += difference * difference;
            ++values;
        }
    }

    void print() const {
        std::cout << "{\"values\":" << values << ",\"changed\":" << changed
                  << ",\"bitwise_equal\":" << (changed == 0 ? "true" : "false")
                  << ",\"max_abs\":" << max_abs
                  << ",\"rmse\":" << std::sqrt(square_sum / std::max<size_t>(values, 1))
                  << ",\"greedy_mismatches\":" << greedy_mismatches << '}';
    }
};

static std::vector<float> read_logits(const std::filesystem::path & path, size_t values) {
    if (std::filesystem::file_size(path) != values * sizeof(float)) {
        throw std::runtime_error("reference logits size mismatch");
    }
    std::vector<float> result(values);
    std::ifstream source(path, std::ios::binary);
    source.read(reinterpret_cast<char *>(result.data()), result.size() * sizeof(float));
    if (!source) {
        throw std::runtime_error("reference logits read failed");
    }
    return result;
}

static void generate_reference(llama_context * context, const Corpus & cases, int steps, int vocabulary,
                               const std::filesystem::path & output_dir) {
    Corpus inputs;
    Corpus predictions;
    Batch batch;
    for (const auto & [name, prompt] : cases) {
        prefill(context, prompt);
        std::ofstream output(output_dir / (name + ".f32"), std::ios::binary);
        llama_token next = greedy(logits_at(context, -1), vocabulary);
        for (int step = 0; step < steps; ++step) {
            inputs[name].push_back(next);
            batch.fill(inputs[name], step, 1, static_cast<int>(prompt.size()) + step);
            decode(context, batch.value);
            auto * logits = logits_at(context, 0);
            for (int token = 0; token < vocabulary; ++token) {
                if (!std::isfinite(logits[token])) {
                    throw std::runtime_error("non-finite reference logits");
                }
            }
            output.write(reinterpret_cast<const char *>(logits), vocabulary * sizeof(float));
            next = greedy(logits, vocabulary);
            predictions[name].push_back(next);
        }
        if (!output) {
            throw std::runtime_error("reference logits write failed");
        }
        std::cout << "DECODE_VERIFY_REFERENCE={\"case\":\"" << name
                  << "\",\"positions\":" << steps << ",\"vocab\":" << vocabulary << "}\n" << std::flush;
    }
    write_corpus(output_dir / "oracle-inputs.tsv", inputs);
    write_corpus(output_dir / "oracle-next.tsv", predictions);
}

static void check_outputs(llama_context * context, const std::string & name, const Tokens & prompt,
                          const Tokens & inputs, int width, int snapshots, int vocabulary,
                          const std::filesystem::path & output_dir) {
    auto reference = read_logits(output_dir / (name + ".f32"), inputs.size() * vocabulary);
    prefill(context, prompt);
    Batch batch;
    Difference difference;
    for (int offset = 0; offset < static_cast<int>(inputs.size()); offset += width) {
        batch.fill(inputs, offset, width, static_cast<int>(prompt.size()) + offset);
        decode(context, batch.value);
        for (int index = 0; index < width; ++index) {
            difference.add(logits_at(context, index), reference.data() + (offset + index) * vocabulary, vocabulary);
        }
    }
    std::cout << "DECODE_VERIFY_CHECK={\"case\":\"" << name << "\",\"width\":" << width
              << ",\"snapshots\":" << snapshots << ",\"positions\":" << inputs.size() << ",\"difference\":";
    difference.print();
    std::cout << "}\n" << std::flush;
    if (width == 1 && snapshots == 0 && difference.changed) {
        throw std::runtime_error("M1 reference is not reproducible");
    }
}

static void check_rollback(llama_context * context, const std::string & name, const Tokens & prompt,
                           const Tokens & inputs, int width, int vocabulary,
                           const std::filesystem::path & output_dir) {
    auto reference = read_logits(output_dir / (name + ".f32"), inputs.size() * vocabulary);
    Batch batch;
    for (int keep = 1; keep < width; ++keep) {
        prefill(context, prompt);
        batch.fill(inputs, 0, width, static_cast<int>(prompt.size()));
        decode(context, batch.value);
        const float * original = logits_at(context, keep);
        std::vector<float> batched(original, original + vocabulary);
        auto rejected = inputs;
        for (int index = keep; index < width; ++index) {
            rejected[index] = static_cast<llama_token>((static_cast<int64_t>(inputs[index]) + vocabulary / 2 + index) % vocabulary);
        }
        prefill(context, prompt);
        batch.fill(rejected, 0, width, static_cast<int>(prompt.size()));
        decode(context, batch.value);
        auto start = Clock::now();
        bool removed = llama_memory_seq_rm(llama_get_memory(context), 0,
                                            static_cast<int>(prompt.size()) + keep, -1);
        double remove_ms = elapsed_ms(start);
        if (!removed || llama_memory_seq_pos_max(llama_get_memory(context), 0) !=
                            static_cast<int>(prompt.size()) + keep - 1) {
            throw std::runtime_error("partial rollback failed");
        }
        batch.fill(inputs, keep, 1, static_cast<int>(prompt.size()) + keep);
        start = Clock::now();
        decode(context, batch.value);
        double resume_ms = elapsed_ms(start);
        const float * resumed = logits_at(context, 0);
        std::vector<float> actual(resumed, resumed + vocabulary);
        Difference serial_difference;
        Difference batched_difference;
        serial_difference.add(actual.data(), reference.data() + keep * vocabulary, vocabulary);
        batched_difference.add(actual.data(), batched.data(), vocabulary);
        prefill(context, prompt);
        for (int step = 0; step <= keep; ++step) {
            batch.fill(inputs, step, 1, static_cast<int>(prompt.size()) + step);
            decode(context, batch.value);
        }
        Difference replay_difference;
        replay_difference.add(actual.data(), logits_at(context, 0), vocabulary);
        std::cout << "DECODE_VERIFY_ROLLBACK={\"case\":\"" << name << "\",\"width\":" << width
                  << ",\"snapshots\":" << width - 1 << ",\"keep\":" << keep
                  << ",\"rejected_suffix_mutated\":true"
                  << ",\"remove_ms\":" << remove_ms << ",\"resume_decode_ms\":" << resume_ms
                  << ",\"against_serial\":";
        serial_difference.print();
        std::cout << ",\"against_batched\":";
        batched_difference.print();
        std::cout << ",\"against_snapshot_replay\":";
        replay_difference.print();
        std::cout << "}\n" << std::flush;
    }
}

static void time_run(llama_context * context, const std::string & name, const Tokens & prompt,
                     const Tokens & inputs, const Tokens & expected, int width, int snapshots,
                     int vocabulary, int pair_width, int pair_snapshots, const std::string & role,
                     int round, int order, bool warmup) {
    prefill(context, prompt);
    Batch batch;
    Tokens predictions(inputs.size());
    double decode_ms = 0;
    double scan_ms = 0;
    auto start = Clock::now();
    for (int offset = 0; offset < static_cast<int>(inputs.size()); offset += width) {
        batch.fill(inputs, offset, width, static_cast<int>(prompt.size()) + offset);
        auto decode_start = Clock::now();
        decode(context, batch.value);
        decode_ms += elapsed_ms(decode_start);
        auto scan_start = Clock::now();
        for (int index = 0; index < width; ++index) {
            predictions[offset + index] = greedy(logits_at(context, index), vocabulary);
        }
        scan_ms += elapsed_ms(scan_start);
    }
    double total_ms = elapsed_ms(start);
    int mismatches = 0;
    for (size_t index = 0; index < predictions.size(); ++index) {
        mismatches += predictions[index] != expected[index];
    }
    std::cout << "DECODE_VERIFY_RUN={\"case\":\"" << name << "\",\"width\":" << width
              << ",\"snapshots\":" << snapshots << ",\"pair_width\":" << pair_width
              << ",\"pair_snapshots\":" << pair_snapshots << ",\"role\":\"" << role
              << "\",\"round\":" << round << ",\"order\":" << order
              << ",\"warmup\":" << (warmup ? "true" : "false") << ",\"positions\":" << inputs.size()
              << ",\"elapsed_ms\":" << total_ms << ",\"decode_ms\":" << decode_ms
              << ",\"greedy_scan_ms\":" << scan_ms << ",\"greedy_mismatches\":" << mismatches
              << ",\"oracle_tokens_per_second\":" << inputs.size() * 1000.0 / total_ms << "}\n" << std::flush;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 9 && argc != 10) {
            throw std::runtime_error("usage: benchmark_decode_verify MODEL CASES OUTPUT_DIR STEPS ROUNDS WARMUPS MAX_WIDTH check|time|all [MIN_WIDTH]");
        }
        int steps = integer(argv[4], 2, 256);
        int rounds = integer(argv[5], 1, 16);
        int warmups = integer(argv[6], 0, 8);
        int max_width = integer(argv[7], 1, 8);
        int min_width = argc == 10 ? integer(argv[9], 2, 8) : 2;
        std::string mode = argv[8];
        if ((max_width != 1 && max_width != 2 && max_width != 4 && max_width != 8) ||
            (min_width != 2 && min_width != 4 && min_width != 8) || min_width > max_width ||
            steps % max_width || steps < 2 * max_width ||
            (mode != "check" && mode != "time" && mode != "all")) {
            throw std::runtime_error("invalid benchmark configuration");
        }
        const std::filesystem::path output_dir(argv[3]);
        auto cases = load_corpus(argv[2]);
        for (const auto & [name, prompt] : cases) {
            if (prompt.size() + steps > 1152) {
                throw std::runtime_error("context overflow: " + name);
            }
        }
        if (mode != "time" && !std::filesystem::create_directory(output_dir)) {
            throw std::runtime_error("reference directory already exists");
        }
        ggml_backend_load_all_from_path(std::getenv("LLAMA_BENCH_BACKEND_DIR"));
        llama_backend_init();
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], params), llama_model_free);
        if (!model) {
            throw std::runtime_error("model load failed");
        }
        int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        auto validate = [vocabulary](const Corpus & corpus) {
            for (const auto & [name, tokens] : corpus) {
                for (auto token : tokens) {
                    if (token >= vocabulary) {
                        throw std::runtime_error("token outside vocabulary: " + name);
                    }
                }
            }
        };
        validate(cases);
        std::cout << std::setprecision(10);
        std::cout << "DECODE_VERIFY_INIT={\"oracle\":true,\"real_generation_speedup\":false,\"gpu_layers\":0,"
                     "\"all_position_logits\":true,\"threads\":4,\"n_ctx\":1152,\"n_ubatch\":128,"
                     "\"flash_attention\":false,\"vocab\":" << vocabulary << ",\"steps\":" << steps
                  << ",\"rounds\":" << rounds << ",\"warmups\":" << warmups << ",\"max_width\":" << max_width
                  << ",\"min_width\":" << min_width
                  << ",\"mode\":\"" << mode << "\"}\n" << std::flush;
        auto baseline = make_context(model.get(), 0);
        if (mode != "time") {
            generate_reference(baseline.get(), cases, steps, vocabulary, output_dir);
        }
        auto inputs = load_corpus(output_dir / "oracle-inputs.tsv");
        auto predictions = load_corpus(output_dir / "oracle-next.tsv");
        validate(inputs);
        validate(predictions);
        if (inputs.size() != cases.size() || predictions.size() != cases.size()) {
            throw std::runtime_error("reference case count mismatch");
        }
        for (const auto & [name, prompt] : cases) {
            if (inputs.at(name).size() != static_cast<size_t>(steps) || predictions.at(name).size() != inputs.at(name).size()) {
                throw std::runtime_error("reference token count mismatch");
            }
            if (mode != "time") {
                check_outputs(baseline.get(), name, prompt, inputs.at(name), 1, 0, vocabulary, output_dir);
            }
        }
        for (int width = min_width; width <= max_width; width *= 2) {
            for (int snapshots : {0, width - 1}) {
                auto candidate = make_context(model.get(), snapshots);
                for (const auto & [name, prompt] : cases) {
                    if (mode != "time") {
                        check_outputs(candidate.get(), name, prompt, inputs.at(name), width, snapshots, vocabulary, output_dir);
                        if (snapshots) {
                            check_rollback(candidate.get(), name, prompt, inputs.at(name), width, vocabulary, output_dir);
                        }
                    }
                }
                if (mode == "check") {
                    continue;
                }
                for (int warmup = 0; warmup < warmups; ++warmup) {
                    for (const auto & [name, prompt] : cases) {
                        time_run(baseline.get(), name, prompt, inputs.at(name), predictions.at(name), 1, 0,
                                 vocabulary, width, snapshots, "baseline", warmup, -1, true);
                        time_run(candidate.get(), name, prompt, inputs.at(name), predictions.at(name), width, snapshots,
                                 vocabulary, width, snapshots, "candidate", warmup, -1, true);
                    }
                }
                for (int round = 0; round < rounds; ++round) {
                    for (int order = 0; order < 4; ++order) {
                        bool is_baseline = order == 0 || order == 3;
                        for (const auto & [name, prompt] : cases) {
                            time_run(is_baseline ? baseline.get() : candidate.get(), name, prompt,
                                     inputs.at(name), predictions.at(name), is_baseline ? 1 : width,
                                     is_baseline ? 0 : snapshots, vocabulary, width, snapshots,
                                     is_baseline ? "baseline" : "candidate", round, order, false);
                        }
                    }
                }
            }
        }
        baseline.reset();
        model.reset();
        llama_backend_free();
        std::cout << "DECODE_VERIFY_COMPLETE={\"complete\":true,\"mode\":\"" << mode << "\"}\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "benchmark_decode_verify: " << error.what() << '\n';
        return 1;
    }
}
