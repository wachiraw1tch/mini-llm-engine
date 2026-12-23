#include<cstdint>
#include<fstream>
#include<cstring>
#include<iostream>
#include<vector>
#include "ops.hpp"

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


int main() {
    //เช็กขนาดตอนคอมไพล์
    static_assert(sizeof(ModelHeader) == 40, "Header must be 40 bytes!"); //ตัวตรวจเช็ก ตั้งแต่ตอนคอมไพล์ (ก่อนโปรแกรมจะรันด้วยซ้ำ) ว่าขนาดของ ModelHeader เท่ากับ 40 bytes จริงไหม

    //เปิดไฟล์ Binary
    std::ifstream  file("weights/tiny_qwen_fp32.bin", std::ios::binary);
    if (!file){                     //เช็กว่าเปิดไฟล์สำเร็จไหม
        std::cout << "ERROR: cannot open file\n";
        return 1;
    }

    //เทไบต์ดิบ 40 bytes จากไฟล์เข้า struct
    ModelHeader header{};
    file.read(reinterpret_cast<char*>(&header), sizeof(ModelHeader));
    if(!file){
        std::cout << "ERROR: failed to read header\n";
        return 1;
    }

    //ตรวจ Magic Bytes และพิมพ์ค่าเช็ก
    if (memcmp(header.magic, "QWEN", 4) != 0) { //ปรียบเทียบไบต์ดิบ 4 ตัวแรกว่าตรงกับตัวอักษร "QWEN" หรือไม่
        std::cout << "Invalid file format\n";
        return 1;
    }

    // std::cout << "version=" << header.version
    //       << " hidden=" << header.hidden_size
    //       << " layers=" << header.num_hidden_layers
    //       << " heads=" << header.num_attention_heads
    //       << " kv_heads=" << header.num_key_value_heads
    //       << " inter=" << header.intermediate_size
    //       << " vocab=" << header.vocab_size
    //       << " rope_theta=" << header.rope_theta
    //       << " eps=" << header.rms_norm_eps << "\n";

    //อ่านข้อมูล Weight ที่เหลือทั้งหมดเข้า buffer
    // หาขนาดไฟล์ทั้งหมด
    file.seekg(0, std::ios::end);
    std::size_t file_size = static_cast<std::size_t>(file.tellg());
    std::size_t weight_bytes = file_size - sizeof(ModelHeader);
    std::size_t num_floats = weight_bytes / sizeof(float);

    // ย้อนกลับไปตำแหน่งที่ 40 (หลัง Header) แล้วอ่านรวดเดียว
    file.seekg(sizeof(ModelHeader), std::ios::beg);
    ModelWeights weights{};
    weights.buffer.resize(num_floats);
    file.read(reinterpret_cast<char*>(weights.buffer.data()), weight_bytes);

    //เลื่อน Pointer ผูกเข้าแต่ละตัวแปร
    int32_t H = header.hidden_size;
    int32_t head_dim = H / header.num_attention_heads;
    int32_t kv_dim = header.num_key_value_heads * head_dim;
    int32_t I = header.intermediate_size;
    int32_t V = header.vocab_size;

    const float* ptr = weights.buffer.data();
    auto next = [&](std::size_t count) -> const float* {
        const float* p = ptr;
        ptr += count;
        return p;
    };

    //เรียก next(...) ผูก Pointer ให้ครบทุกก้อนตามลำดับในไฟล์
    weights.embed_tokens = next(V * H);

    weights.layers.resize(header.num_hidden_layers);
    for(int i = 0; i < header.num_hidden_layers; ++i){
        auto& layer = weights.layers[i];
        layer.input_layernorm = next(H);
        layer.q_weight        = next(H * H);
        layer.q_bias          = next(H);
        layer.k_weight        = next(kv_dim * H) ; 
        layer.k_bias          = next(kv_dim);
        layer.v_weight        = next(kv_dim * H);
        layer.v_bias          = next(kv_dim);
        layer.o_weight        = next(H * H); 
        layer.post_attention_layernorm = next(H);
        layer.gate_weight     = next(I * H);
        layer.up_weight       = next(I * H); 
        layer.down_weight     = next(H * I);
    }

    weights.final_norm = next(H);

    //เช็กว่า Pointer เดินมาชนท้าย buffer พอดีเป๊ะ (90,688 ตัว)
    std::size_t used = static_cast<std::size_t>(ptr - weights.buffer.data());
    if (used != num_floats) {
    std::cout << "ERROR: weight size mismatch! used=" << used
              << " expected=" << num_floats << "\n";
    return 1;
    }

    //พิมพ์ค่า 5 ตัวแรกของ emb7 ออกมาเทียบกับ PyTorch
    const float* emb7 = weights.embed_tokens + 7 * H;
    std::cout << "C++ embed[7][:5]: ";
    for (int i = 0; i < 5; ++i) {
    std::cout << emb7[i] << " ";
    }
    std::cout << "\n";
    
    std::vector<float> norm_out(H);
    std::vector<float> q_out(H);

    rmsnorm(norm_out.data(), emb7, weights.layers[0].input_layernorm, H, header.rms_norm_eps);
    linear(q_out.data(), norm_out.data(), weights.layers[0].q_weight, weights.layers[0].q_bias, H, H);

    std::cout << "C++ q[:5]: ";
    for (int i = 0; i < 5; ++i) {
    std::cout << q_out[i] << " ";
    }
    std::cout << "\n";

    apply_rope(q_out.data(), header.num_attention_heads, head_dim, 3, header.rope_theta);
    std::cout << "C++ q_rope[:5]: ";
    for (int i = 0; i < 5; ++i) {
    std::cout << q_out[i] << " ";
    }
    std::cout << "\n";

    RunState state(header, 64);
    std::vector<int> tokens = {1, 15, 42, 7};
    for (std::size_t pos = 0; pos < tokens.size(); ++pos) {
        forward(header, weights, state, tokens[pos], pos);
    }

    std::cout << "C++ logits[:5]: ";
    for (int i = 0; i < 5; ++i) {
        std::cout << state.logits[i] << " ";
    }
    std::cout << "\n";

}

