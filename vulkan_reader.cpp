#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

struct Reader {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    llama_batch_ext * batch = nullptr;
    std::string device;
    std::map<std::string, std::vector<float> *> wanted;
    std::vector<std::vector<float>> queries, keys;
    size_t expected = 0, taken = 0;
    bool failed = false;
};

static bool on_node(ggml_tensor * node, bool ask, void * data) {
    auto & reader = *static_cast<Reader *>(data);
    // llama.cpp gives the same name to the values before rotation.
    if (node->op != GGML_OP_ROPE) return !ask;
    auto found = reader.wanted.find(node->name);
    if (found == reader.wanted.end()) return !ask;
    if (ask) return true;
    if (node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
        reader.failed = true;
        return false;
    }
    auto & out = *found->second;
    const size_t before = out.size();
    out.resize(before + ggml_nelements(node));
    ggml_backend_tensor_get(node, out.data() + before, 0, ggml_nbytes(node));
    return ++reader.taken < reader.expected;
}

static void quiet(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) fputs(text, stderr);
}

extern "C" {

void reader_close(Reader * reader) {
    if (!reader) return;
    if (reader->batch) llama_batch_ext_free(reader->batch);
    if (reader->context) llama_free(reader->context);
    if (reader->model) llama_model_free(reader->model);
    delete reader;
}

// Returns null when there is no GPU, so ranking never falls back to the CPU unnoticed.
Reader * reader_open(const char * path, const int32_t * layers, int32_t layer_count, int32_t max_tokens, int32_t ubatch) {
    llama_log_set(quiet, nullptr);
    ggml_backend_load_all();
    llama_backend_init();
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !gpu; i++) {
        auto device = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(device);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) gpu = device;
    }
    if (!gpu) return nullptr;

    auto reader = new Reader;
    reader->device = ggml_backend_dev_description(gpu);
    ggml_backend_dev_t devices[] = {gpu, nullptr};
    auto model_options = llama_model_default_params();
    model_options.devices = devices;
    model_options.n_gpu_layers = -1;
    reader->model = llama_model_load_from_file(path, model_options);
    if (!reader->model) return reader_close(reader), nullptr;

    reader->queries.resize(layer_count);
    reader->keys.resize(layer_count);
    for (int32_t i = 0; i < layer_count; i++) {
        reader->wanted["Qcur-" + std::to_string(layers[i])] = &reader->queries[i];
        reader->wanted["Kcur-" + std::to_string(layers[i])] = &reader->keys[i];
    }
    reader->expected = reader->wanted.size();

    auto options = llama_context_default_params();
    options.n_ctx = max_tokens;
    options.n_batch = ubatch;
    options.n_ubatch = ubatch;
    options.n_seq_max = 1;
    options.n_outputs_max = 1;
    options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    options.cb_eval = on_node;
    options.cb_eval_user_data = reader;
    options.no_perf = true;
    reader->context = llama_init_from_model(reader->model, options);
    if (!reader->context) return reader_close(reader), nullptr;
    reader->batch = llama_batch_ext_init(reader->context);
    return reader;
}

const char * reader_device(const Reader * reader) { return reader->device.c_str(); }

// Forgets every token from `keep` on, then reads `count` more. Returns 0 on success.
int32_t reader_read(Reader * reader, const int32_t * tokens, int32_t count, int32_t keep) {
    for (auto & values : reader->queries) values.clear();
    for (auto & values : reader->keys) values.clear();
    if (!llama_memory_seq_rm(llama_get_memory(reader->context), 0, keep, -1)) return -100;
    const int32_t step = llama_n_ubatch(reader->context);
    for (int32_t start = 0; start < count; start += step) {
        llama_batch_ext_clear(reader->batch);
        for (int32_t i = start; i < count && i < start + step; i++) {
            const llama_pos position = keep + i;
            const int32_t at = llama_batch_ext_add_token(reader->batch, 0, tokens[i]);
            if (at < 0 || !llama_batch_ext_set_pos(reader->batch, at, &position)) return -101;
        }
        reader->taken = 0;
        const int32_t status = llama_process(reader->context, LLAMA_PROCESS_TYPE_DECODE, reader->batch);
        if (status) return status;
        if (reader->failed || reader->taken != reader->expected) return -102;
    }
    return 0;
}

// Shaped [token][head][dimension]; valid until the next reader_read.
const float * reader_values(const Reader * reader, int32_t layer, int32_t is_key, int64_t * length) {
    const auto & values = (is_key ? reader->keys : reader->queries)[layer];
    *length = static_cast<int64_t>(values.size());
    return values.data();
}

}
