#include<cstdint>
#include<fstream>
#include<cstring>
#include<iostream>
#include<vector>
#include "ops.hpp"
#include<algorithm>
#include<chrono>
#include<random>
#include<sstream>
#include<string>

// ===== step 1.1 =====

//นิยามพิมพ์เขียวของ Header
struct ModelHeader {
    char magic[4]; // 4s
    int32_t version; // i
    int32_t hidden_size; // i
    int32_t num_hidden_layers;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t intermediate_size;
    int32_t vocab_size;
    float rope_theta;
    float rms_norm_eps;
};

// ===== Step 1.2: โหลด Weight เข้า RAM + ผูก Pointer ชี้ทุก Layer =====

//struct สำหรับเก็บ Pointer
struct LayerWeights {
    const float* input_layernorm;
    const float* q_weight;
    const float* q_bias;
    const float* k_weight;
    const float* k_bias;
    const float* v_weight;
    const float* v_bias;
    const float* o_weight;
    const float* post_attention_layernorm;
    const float* gate_weight;
    const float* up_weight;
    const float* down_weight;
};
struct ModelWeights {
    std::vector<float> buffer;       // เจ้าของ RAM ตัวจริงที่เก็บ float ทั้ง 90,688 ตัว
    const float* embed_tokens;
    std::vector<LayerWeights> layers;
    const float* final_norm;
};

// =====step 1.4 ประกอบร่าง Full Forward Pass + GQA =====

struct RunState {
    std::size_t max_seq_len;
    std::vector<float> x;           // hidden state ปัจจุบัน [H]
    std::vector<float> xb;          // buffer หลัง norm / ผล attention [H]
    std::vector<float> xb2;         // buffer หลัง o_proj / down_proj [H]
    std::vector<float> q;           // Query [H]
    std::vector<float> k;           // Key [kv_dim]
    std::vector<float> v;           // Value [kv_dim]
    std::vector<float> att;         // คะแนน attention 1 หัว [max_seq_len]
    std::vector<float> hb;          // MLP gate / ผล swiglu [I]
    std::vector<float> hb2;         // MLP up [I]
    std::vector<float> logits;      // คะแนนคำตอบสุดท้าย [V]
    std::vector<float> key_cache;   // [num_layers * max_seq_len * kv_dim]
    std::vector<float> value_cache; // [num_layers * max_seq_len * kv_dim]

//สร้าง RunState (พื้นที่ทำงานชั่วคราว + KV Cache)
    RunState(const ModelHeader& h, std::size_t max_len) : max_seq_len(max_len) {
        std::size_t H = h.hidden_size;
        std::size_t head_dim = H / h.num_attention_heads;
        std::size_t kv_dim = h.num_key_value_heads * head_dim;
        std::size_t I = h.intermediate_size;
        std::size_t V = h.vocab_size;
        std::size_t L = h.num_hidden_layers;

        x.resize(H);
        xb.resize(H);
        xb2.resize(H);
        q.resize(H);
        k.resize(kv_dim);
        v.resize(kv_dim);
        att.resize(max_len);
        hb.resize(I);
        hb2.resize(I);
        logits.resize(V);
        key_cache.resize(L * max_len * kv_dim);
        value_cache.resize(L * max_len * kv_dim);
    }
};

void forward(
    const ModelHeader& h,
    const ModelWeights& w,
    RunState& s,
    int token,
    std::size_t pos
) {
    std::size_t H = h.hidden_size;
    std::size_t head_dim = H / h.num_attention_heads;
    std::size_t kv_dim = h.num_key_value_heads * head_dim;
    std::size_t I = h.intermediate_size;
    std::size_t V = h.vocab_size;
    std::size_t kv_mul = h.num_attention_heads / h.num_key_value_heads; // GQA ratio = 2
    float att_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // 1. ก๊อปปี้ Embedding ของ token นี้ลง s.x
    const float* emb = w.embed_tokens + static_cast<std::size_t>(token) * H;
    std::memcpy(s.x.data(), emb, H * sizeof(float));

    // 2. วนผ่านทุก Transformer Layer
    for (std::size_t l = 0; l < static_cast<std::size_t>(h.num_hidden_layers); ++l) {
        const auto& layer = w.layers[l];

        // --- Attention Pre-Norm + QKV Projection + RoPE ---
        // 1) ทำ RMSNorm กับ s.x แล้วเก็บผลไว้ใน s.xb
        rmsnorm(s.xb.data(), s.x.data(), layer.input_layernorm, H, h.rms_norm_eps);

        // 2-4) แตก s.xb ไปเป็น Query, Key, Value
        linear(s.q.data(), s.xb.data(), layer.q_weight, layer.q_bias, H, H);
        linear(s.k.data(), s.xb.data(), layer.k_weight, layer.k_bias, kv_dim, H);
        linear(s.v.data(), s.xb.data(), layer.v_weight, layer.v_bias, kv_dim, H);

        // 5) หมุนตำแหน่ง (RoPE) เฉพาะ Q กับ K (V ไม่ต้องหมุน)
        apply_rope(s.q.data(), h.num_attention_heads, head_dim, pos, h.rope_theta);
        apply_rope(s.k.data(), h.num_key_value_heads, head_dim, pos, h.rope_theta);


        // 3. เก็บ k และ v ที่หมุนแล้วลง KV Cache ของ layer l ตำแหน่ง pos
        std::size_t cache_offset = (l * s.max_seq_len + pos) * kv_dim;
        std::memcpy(s.key_cache.data() + cache_offset, s.k.data(), kv_dim * sizeof(float));
        std::memcpy(s.value_cache.data() + cache_offset, s.v.data(), kv_dim * sizeof(float));

        // 4. Grouped-Query Attention (GQA) ทีละหัว
        for (std::size_t head = 0; head < static_cast<std::size_t>(h.num_attention_heads); ++head) {
            const float* q_h = s.q.data() + head * head_dim;
            std::size_t kv_head = head / kv_mul; // หัว Q 0,1 ใช้ KV หัว 0 | หัว Q 2,3 ใช้ KV หัว 1

            // คำนวณ Q · K / sqrt(head_dim) กับทุก token ตั้งแต่ t = 0 ถึง pos
            for (std::size_t t = 0; t <= pos; ++t) {
                const float* k_t = s.key_cache.data() + (l * s.max_seq_len + t) * kv_dim + kv_head * head_dim;
                float score = 0.0f;
                for (std::size_t d = 0; d < head_dim; ++d) {
                    score += q_h[d] * k_t[d];
                }
                s.att[t] = score * att_scale;
            }

            softmax(s.att.data(), pos + 1);

            // หาผลรวมถ่วงน้ำหนักของ V เก็บลง s.xb (ช่องของหัว head)
            float* out_h = s.xb.data() + head * head_dim;
            for (std::size_t d = 0; d < head_dim; ++d) out_h[d] = 0.0f;

            for (std::size_t t = 0; t <= pos; ++t) {
                const float* v_t = s.value_cache.data() + (l * s.max_seq_len + t) * kv_dim + kv_head * head_dim;
                float weight = s.att[t];
                for (std::size_t d = 0; d < head_dim; ++d) {
                    out_h[d] += weight * v_t[d];
                }
            }
        }

        // --- Output Projection + Residual Connection ---
        // 1) linear: s.xb -> s.xb2 (ใช้ layer.o_weight, bias=nullptr, out=H, in=H)
        linear(s.xb2.data(), s.xb.data(), layer.o_weight, nullptr, H, H);
        // 2) Residual: 
        for(std::size_t i = 0; i < H; ++i){
            s.x[i] += s.xb2[i];
        }

        // --- MLP (Post-Norm + SwiGLU + Residual) ---
        // 1) rmsnorm: s.x -> s.xb (ใช้ layer.post_attention_layernorm)
        rmsnorm(s.xb.data(), s.x.data(),layer.post_attention_layernorm, H, h.rms_norm_eps);
        // 2) linear:  s.xb -> s.hb  (ใช้ layer.gate_weight, nullptr, out=I, in=H)
        linear(s.hb.data(), s.xb.data(), layer.gate_weight, nullptr, I, H );
        // 3) linear:  s.xb -> s.hb2 (ใช้ layer.up_weight,   nullptr, out=I, in=H)
        linear(s.hb2.data(), s.xb.data(), layer.up_weight,   nullptr, I, H);
        // 4) swiglu:  (out=s.hb, gate=s.hb, up=s.hb2, size=I)
        swiglu(s.hb.data(), s.hb.data(), s.hb2.data(), I);
        // 5) linear:  s.hb -> s.xb2 (ใช้ layer.down_weight, nullptr, out=H, in=I)
        linear(s.xb2.data(), s.hb.data(), layer.down_weight, nullptr, H, I);
        // 6) Residual
        for(std::size_t i = 0; i < H; ++i){
            s.x[i] += s.xb2[i];
        }
    }

    // --- Final RMSNorm + LM Head ---
    // 1) rmsnorm: s.x -> s.x 
    rmsnorm( s.x.data(), s.x.data(), w.final_norm, H, h.rms_norm_eps);
    // 2) linear:  s.x -> s.logits (ใช้ w.embed_tokens เพราะ Qwen2 tie weights, bias=nullptr, out=V, in=H)
    linear(s.logits.data(), s.x.data(), w.embed_tokens,nullptr, V, H); 
}

int sample_argmax(const float* logits, std::size_t vocab_size) {
    int best = 0;
    float best_val = logits[0];
    for (std::size_t i = 1; i < vocab_size; ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best = static_cast<int>(i);
        }
    }
    return best;
}

int sample_top_p(
    std::vector<float>& logits,
    float temperature,
    float top_p,
    std::mt19937& rng
) {
    if (temperature <= 0.0f) {
        return sample_argmax(logits.data(), logits.size());
    }

    // 1. หารด้วย temperature แล้วทำ softmax
    for (float& v : logits) v /= temperature;
    softmax(logits.data(), logits.size());

    // 2. เรียง (prob, token_id) จากมากไปน้อย
    std::vector<std::pair<float, int>> probs;
    probs.reserve(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] > 1e-6f) { // ตัดหางเล็ก ๆ ทิ้งช่วยให้ sort เร็วขึ้นมาก
            probs.emplace_back(logits[i], static_cast<int>(i));
        }
    }
    std::sort(probs.begin(), probs.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    // 3. ตัดเฉพาะกลุ่มบนที่ผลรวมความน่าจะเป็นแตะ top_p
    float cum_prob = 0.0f;
    std::size_t cutoff = probs.size();
    for (std::size_t i = 0; i < probs.size(); ++i) {
        cum_prob += probs[i].first;
        if (cum_prob >= top_p) {
            cutoff = i + 1;
            break;
        }
    }

    // 4. สุ่มเลือก 1 token ตามน้ำหนักความน่าจะเป็น
    std::uniform_real_distribution<float> dist(0.0f, cum_prob);
    float r = dist(rng);
    float acc = 0.0f;
    for (std::size_t i = 0; i < cutoff; ++i) {
        acc += probs[i].first;
        if (r <= acc) return probs[i].second;
    }
    return probs[cutoff - 1].second;
}



int main(int argc, char** argv) {
    // 1. อ่าน CLI arguments
    std::string model_path = "weights/qwen2.5-0.5b-fp32.bin";
    std::string tokens_str = "785,6722,315,9625,374"; // "The capital of France is"
    std::size_t max_new_tokens = 20;
    float temperature = 0.0f;
    float top_p = 0.9f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (arg == "--tokens" && i + 1 < argc) tokens_str = argv[++i];
        else if (arg == "--steps" && i + 1 < argc) max_new_tokens = std::stoul(argv[++i]);
        else if (arg == "--temp" && i + 1 < argc) temperature = std::stof(argv[++i]);
        else if (arg == "--top-p" && i + 1 < argc) top_p = std::stof(argv[++i]);
    }

    // แปลง "785,6722,315,9625,374" -> vector<int>
    std::vector<int> prompt_tokens;
    {
        std::stringstream ss(tokens_str);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) prompt_tokens.push_back(std::stoi(item));
        }
    }
    if (prompt_tokens.empty()) {
        std::cerr << "ERROR: empty prompt tokens\n";
        return 1;
    }

    static_assert(sizeof(ModelHeader) == 40, "Header must be 40 bytes!");

    // 2. เปิดไฟล์ Binary ตาม model_path
    auto t_load_start = std::chrono::steady_clock::now();
    std::ifstream file(model_path, std::ios::binary);
    if (!file) {
        std::cerr << "ERROR: cannot open file: " << model_path << "\n";
        return 1;
    }

    ModelHeader header{};
    file.read(reinterpret_cast<char*>(&header), sizeof(ModelHeader));
    if (!file) {
        std::cerr << "ERROR: failed to read header\n";
        return 1;
    }
    if (std::memcmp(header.magic, "QWEN", 4) != 0) {
        std::cerr << "ERROR: invalid file format\n";
        return 1;
    }

    // 3. อ่าน Weight ทั้งหมดเข้า buffer
    file.seekg(0, std::ios::end);
    std::size_t file_size = static_cast<std::size_t>(file.tellg());
    std::size_t weight_bytes = file_size - sizeof(ModelHeader);
    std::size_t num_floats = weight_bytes / sizeof(float);

    file.seekg(sizeof(ModelHeader), std::ios::beg);
    ModelWeights weights{};
    weights.buffer.resize(num_floats);
    file.read(reinterpret_cast<char*>(weights.buffer.data()), static_cast<std::streamsize>(weight_bytes));
    if (!file) {
        std::cerr << "ERROR: failed to read weights\n";
        return 1;
    }

    // 4. ผูก Pointer ให้ทุกชั้น (ใช้ std::size_t กันเลขล้น)
    std::size_t H = static_cast<std::size_t>(header.hidden_size);
    std::size_t head_dim = H / static_cast<std::size_t>(header.num_attention_heads);
    std::size_t kv_dim = static_cast<std::size_t>(header.num_key_value_heads) * head_dim;
    std::size_t I = static_cast<std::size_t>(header.intermediate_size);
    std::size_t V = static_cast<std::size_t>(header.vocab_size);

    const float* ptr = weights.buffer.data();
    auto next = [&](std::size_t count) -> const float* {
        const float* p = ptr;
        ptr += count;
        return p;
    };

    weights.embed_tokens = next(V * H);
    weights.layers.resize(header.num_hidden_layers);
    for (int i = 0; i < header.num_hidden_layers; ++i) {
        auto& layer = weights.layers[i];
        layer.input_layernorm          = next(H);
        layer.q_weight                 = next(H * H);
        layer.q_bias                   = next(H);
        layer.k_weight                 = next(kv_dim * H);
        layer.k_bias                   = next(kv_dim);
        layer.v_weight                 = next(kv_dim * H);
        layer.v_bias                   = next(kv_dim);
        layer.o_weight                 = next(H * H);
        layer.post_attention_layernorm = next(H);
        layer.gate_weight              = next(I * H);
        layer.up_weight                = next(I * H);
        layer.down_weight              = next(H * I);
    }
    weights.final_norm = next(H);

    std::size_t used = static_cast<std::size_t>(ptr - weights.buffer.data());
    if (used != num_floats) {
        std::cerr << "ERROR: weight size mismatch! used=" << used
                  << " expected=" << num_floats << "\n";
        return 1;
    }

    auto t_load_end = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();
    std::cerr << "[Engine] Loaded " << model_path << " (" << load_ms << " ms)\n";

    // 5. จอง RunState และรัน Prefill + Decode
    std::size_t max_seq_len = prompt_tokens.size() + max_new_tokens + 8;
    RunState state(header, max_seq_len);
    std::mt19937 rng(42);

    constexpr int EOS_IM_END = 151645;     // <|im_end|>
    constexpr int EOS_ENDOFTEXT = 151643;  // <|endoftext|>

    // Prefill: ป้อน Prompt ทีละ token เข้า KV Cache
    auto t_prefill_start = std::chrono::steady_clock::now();
    for (std::size_t pos = 0; pos < prompt_tokens.size(); ++pos) {
        forward(header, weights, state, prompt_tokens[pos], pos);
    }
    auto t_prefill_end = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();

    // Decode: สร้างคำตอบทีละ token
    auto t_decode_start = std::chrono::steady_clock::now();
    int next_token = sample_top_p(state.logits, temperature, top_p, rng);
    std::size_t generated = 0;

    for (std::size_t step = 0; step < max_new_tokens; ++step) {
        if (next_token == EOS_IM_END || next_token == EOS_ENDOFTEXT) break;

        std::cout << next_token << " " << std::flush;
        ++generated;

        if (step + 1 == max_new_tokens) break;
        std::size_t pos = prompt_tokens.size() + step;
        forward(header, weights, state, next_token, pos);
        next_token = sample_top_p(state.logits, temperature, top_p, rng);
    }
    std::cout << "\n";

    auto t_decode_end = std::chrono::steady_clock::now();
    double decode_sec = std::chrono::duration<double>(t_decode_end - t_decode_start).count();

    std::cerr << "[Stats] Prompt: " << prompt_tokens.size() << " tokens (" << prefill_ms << " ms)"
              << " | Generated: " << generated << " tokens"
              << " | Speed: " << (decode_sec > 0.0 ? generated / decode_sec : 0.0) << " tok/s\n";

    return 0;
}


