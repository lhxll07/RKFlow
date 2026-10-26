#include "llama.h"
#include "ggml-backend.h"
#include "ngram-mod.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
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

static std::map<std::string, Tokens> load_corpus(const char * path, const llama_vocab * vocab) {
    std::ifstream source(path);
    if (!source) {
        throw std::runtime_error("cannot open corpus");
    }
    std::map<std::string, Tokens> result;
    std::string line;
    while (std::getline(source, line)) {
        auto separator = line.find('\t');
        if (separator == std::string::npos) {
            throw std::runtime_error("missing corpus separator");
        }
        std::string name = line.substr(0, separator);
        if (name.empty() || result.count(name) ||
            name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos) {
            throw std::runtime_error("invalid or duplicate case name");
        }
        auto & tokens = result[name];
        std::string content = line.substr(separator + 1);
        if (content.compare(0, 5, "text:") == 0) {
            std::string text;
            for (size_t index = 5; index < content.size(); ++index) {
                if (content[index] == '\\' && index + 1 < content.size()) {
                    ++index;
                    if (content[index] != 'n' && content[index] != '\\') {
                        throw std::runtime_error("unsupported text escape");
                    }
                    text += content[index] == 'n' ? '\n' : '\\';
                } else {
                    text += content[index];
                }
            }
            int required = llama_tokenize(vocab, text.data(), static_cast<int>(text.size()), nullptr, 0, false, true);
            if (required >= 0 || required == std::numeric_limits<int>::min()) {
                throw std::runtime_error("invalid text token count");
            }
            tokens.resize(-required);
            if (llama_tokenize(vocab, text.data(), static_cast<int>(text.size()), tokens.data(),
                               static_cast<int>(tokens.size()), false, true) != -required) {
                throw std::runtime_error("tokenization failed");
            }
        } else {
            std::istringstream stream(content);
            std::string token;
            while (std::getline(stream, token, ',')) {
                tokens.push_back(integer(token, 0, llama_vocab_n_tokens(vocab) - 1));
            }
            if (!content.empty() && content.back() == ',') {
                throw std::runtime_error("empty trailing token");
            }
        }
        if (tokens.empty()) {
            throw std::runtime_error("empty prompt");
        }
    }
    if (result.empty()) {
        throw std::runtime_error("empty corpus");
    }
    return result;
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
        throw std::runtime_error("requested recurrent rollback is unsupported");
    }
    return context;
}

static void decode(llama_context * context, llama_batch batch) {
    if (llama_decode(context, batch)) {
        throw std::runtime_error("llama_decode failed");
    }
    llama_synchronize(context);
}

struct Batch {
    llama_batch value = llama_batch_init(4, 0, 1);

    ~Batch() {
        llama_batch_free(value);
    }

    void fill(const Tokens & tokens, int position) {
        value.n_tokens = static_cast<int>(tokens.size());
        for (int index = 0; index < value.n_tokens; ++index) {
            value.token[index] = tokens[index];
            value.pos[index] = position + index;
            value.n_seq_id[index] = 1;
            value.seq_id[index][0] = 0;
            value.logits[index] = true;
        }
    }
};

static llama_token greedy(llama_context * context, int index, int vocabulary) {
    const float * logits = llama_get_logits_ith(context, index);
    if (!logits) {
        throw std::runtime_error("missing logits");
    }
    int best = 0;
    for (int token = 0; token < vocabulary; ++token) {
        if (!std::isfinite(logits[token])) {
            throw std::runtime_error("non-finite logits");
        }
        if (logits[token] > logits[best]) {
            best = token;
        }
    }
    return best;
}

struct Drafter {
    common_ngram_mod table;
    size_t next = 0;
    int failures = 0;
    int cooldown = 0;

    explicit Drafter(int match) : table(match, 1024 * 1024) {}

    Tokens draft(const Tokens & known, bool adaptive) {
        size_t match = table.get_n();
        while (next + match < known.size()) {
            table.add(known.data() + next++);
        }
        if (adaptive && cooldown > 0) {
            --cooldown;
            return {};
        }
        if (known.size() < match) {
            return {};
        }
        Tokens window(known.end() - match, known.end());
        for (int index = 0; index < 3; ++index) {
            auto token = table.get(window.data() + index);
            if (token == common_ngram_mod::EMPTY) {
                return {};
            }
            window.push_back(token);
        }
        return Tokens(window.end() - 3, window.end());
    }

    void accept(int accepted) {
        failures = accepted == 0 ? failures + 1 : 0;
        if (failures == 2) {
            cooldown = 8;
            failures = 0;
        }
    }
};

struct Result {
    Tokens tokens;
    double total_ms = 0;
    double draft_ms = 0;
    double decode_ms = 0;
    double select_ms = 0;
    double rollback_ms = 0;
    int calls = 0;
    int single_calls = 0;
    int proposed = 0;
    int accepted = 0;
    int discarded_inputs = 0;
    int removed_calls = 0;
    int terminal_drafts = 0;
    std::array<int, 4> accepted_histogram{};
};

static Result generate(llama_context * context, const llama_vocab * vocab, const Tokens & prompt,
                       int steps, const std::string & mode, int match) {
    llama_memory_clear(llama_get_memory(context), true);
    Tokens known = prompt;
    decode(context, llama_batch_get_one(known.data(), static_cast<int>(known.size())));
    Batch batch;
    Result result;
    result.tokens.reserve(steps);
    known.reserve(prompt.size() + steps);
    auto start = Clock::now();
    std::unique_ptr<Drafter> drafter;
    if (mode != "baseline" && mode != "snapshot-only") {
        auto begin = Clock::now();
        drafter = std::make_unique<Drafter>(match);
        result.draft_ms += elapsed_ms(begin);
    }
    auto select_start = Clock::now();
    llama_token pending = greedy(context, -1, llama_vocab_n_tokens(vocab));
    result.select_ms += elapsed_ms(select_start);
    result.tokens.push_back(pending);
    known.push_back(pending);
    int position = static_cast<int>(prompt.size());
    while (result.tokens.size() < static_cast<size_t>(steps) && !llama_vocab_is_eog(vocab, pending)) {
        auto draft_start = Clock::now();
        Tokens inputs{pending};
        if (drafter && result.tokens.size() + 4 <= static_cast<size_t>(steps)) {
            auto draft = drafter->draft(known, mode == "adaptive");
            inputs.insert(inputs.end(), draft.begin(), draft.end());
        }
        result.draft_ms += elapsed_ms(draft_start);
        auto decode_start = Clock::now();
        batch.fill(inputs, position);
        decode(context, batch.value);
        result.decode_ms += elapsed_ms(decode_start);
        ++result.calls;
        result.single_calls += inputs.size() == 1;
        result.proposed += static_cast<int>(inputs.size()) - 1;
        select_start = Clock::now();
        int accepted = 0;
        int keep = 0;
        for (size_t index = 0; index < inputs.size(); ++index) {
            pending = greedy(context, static_cast<int>(index), llama_vocab_n_tokens(vocab));
            result.tokens.push_back(pending);
            known.push_back(pending);
            keep = static_cast<int>(index) + 1;
            bool equal = index + 1 < inputs.size() && pending == inputs[index + 1];
            accepted += equal;
            result.terminal_drafts += equal && llama_vocab_is_eog(vocab, pending);
            if (!equal || llama_vocab_is_eog(vocab, pending)) {
                break;
            }
        }
        result.select_ms += elapsed_ms(select_start);
        result.accepted += accepted;
        if (inputs.size() == 4) {
            ++result.accepted_histogram.at(accepted);
            drafter->accept(accepted);
        }
        if (keep < static_cast<int>(inputs.size())) {
            auto rollback_start = Clock::now();
            if (!llama_memory_seq_rm(llama_get_memory(context), 0, position + keep, -1)) {
                throw std::runtime_error("rejected-suffix rollback failed");
            }
            result.rollback_ms += elapsed_ms(rollback_start);
            ++result.removed_calls;
            result.discarded_inputs += static_cast<int>(inputs.size()) - keep;
        }
        position += keep;
    }
    drafter.reset();
    result.total_ms = elapsed_ms(start);
    return result;
}

static void print_tokens(const Tokens & tokens) {
    std::cout << '[';
    for (size_t index = 0; index < tokens.size(); ++index) {
        std::cout << (index ? "," : "") << tokens[index];
    }
    std::cout << ']';
}

static void print_result(const std::string & name, const std::string & mode, int prompt_tokens,
                         int round, int slot, bool warmup, const Result & result, const Tokens & reference) {
    std::cout << "SPECULATIVE_RUN={\"case\":\"" << name << "\",\"mode\":\"" << mode
              << "\",\"prompt_tokens\":" << prompt_tokens << ",\"round\":" << round
              << ",\"slot\":" << slot << ",\"warmup\":" << (warmup ? "true" : "false")
              << ",\"equal\":" << (result.tokens == reference ? "true" : "false")
              << ",\"output_tokens\":" << result.tokens.size() << ",\"decode_tokens\":" << result.tokens.size() - 1
              << ",\"total_ms\":" << result.total_ms << ",\"draft_ms\":" << result.draft_ms
              << ",\"decode_ms\":" << result.decode_ms << ",\"select_ms\":" << result.select_ms
              << ",\"rollback_ms\":" << result.rollback_ms << ",\"calls\":" << result.calls
              << ",\"single_calls\":" << result.single_calls << ",\"proposed\":" << result.proposed
              << ",\"accepted\":" << result.accepted << ",\"discarded_inputs\":" << result.discarded_inputs
              << ",\"removed_calls\":" << result.removed_calls << ",\"terminal_drafts\":" << result.terminal_drafts
              << ",\"accepted_histogram\":[";
    for (size_t index = 0; index < result.accepted_histogram.size(); ++index) {
        std::cout << (index ? "," : "") << result.accepted_histogram[index];
    }
    std::cout << "],\"tokens\":";
    print_tokens(result.tokens);
    std::cout << "}\n" << std::flush;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 8) {
            throw std::runtime_error("usage: benchmark_decode_speculative MODEL CASES STEPS ROUNDS WARMUPS MATCH ngram|adaptive|snapshot-only");
        }
        int steps = integer(argv[3], 8, 256);
        int rounds = integer(argv[4], 1, 16);
        int warmups = integer(argv[5], 1, 8);
        int match = integer(argv[6], 4, 32);
        std::string mode = argv[7];
        if (mode != "ngram" && mode != "adaptive" && mode != "snapshot-only") {
            throw std::runtime_error("invalid mode");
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
        const auto * vocab = llama_model_get_vocab(model.get());
        auto cases = load_corpus(argv[2], vocab);
        for (const auto & entry : cases) {
            if (entry.second.size() + steps > 1152) {
                throw std::runtime_error("context overflow: " + entry.first);
            }
        }
        auto baseline = make_context(model.get(), 0);
        auto candidate = make_context(model.get(), 3);
        std::cout << std::setprecision(12)
                  << "SPECULATIVE_INIT={\"oracle\":false,\"greedy_only\":true,\"stop_at_eog\":true,"
                     "\"prefill_timed\":false,\"draft_init_timed\":true,\"width\":4,\"snapshots\":3,"
                     "\"threads\":4,\"n_ctx\":1152,\"n_ubatch\":128,\"gpu_layers\":0,\"flash_attention\":false,"
                     "\"vocab\":" << llama_vocab_n_tokens(vocab) << ",\"steps\":" << steps
                  << ",\"rounds\":" << rounds << ",\"warmups\":" << warmups << ",\"match\":" << match
                  << ",\"case_count\":" << cases.size() << ",\"mode\":\"" << mode << "\"}\n" << std::flush;
        for (const auto & [name, prompt] : cases) {
            auto reference = generate(baseline.get(), vocab, prompt, steps, "baseline", match);
            std::cout << "SPECULATIVE_REFERENCE={\"case\":\"" << name << "\",\"tokens\":";
            print_tokens(reference.tokens);
            std::cout << "}\n" << std::flush;
            for (int round = -warmups; round < rounds; ++round) {
                for (int slot = 0; slot < 4; ++slot) {
                    bool use_candidate = slot == 1 || slot == 2;
                    const auto & selected = use_candidate ? mode : std::string("baseline");
                    auto result = generate(use_candidate ? candidate.get() : baseline.get(), vocab,
                                           prompt, steps, selected, match);
                    print_result(name, selected, static_cast<int>(prompt.size()), round, slot, round < 0,
                                 result, reference.tokens);
                    if (result.tokens != reference.tokens) {
                        throw std::runtime_error("full generation differs from baseline: " + name);
                    }
                }
            }
        }
        std::cout << "SPECULATIVE_DONE={\"complete\":true}\n" << std::flush;
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "benchmark_decode_speculative: " << error.what() << '\n';
        return 1;
    }
}
