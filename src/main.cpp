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

int main() {
    //เช็กขนาดตอนคอมไพล์
    static_assert(sizeof(ModelHeader) == 40, "Header must be 40 bytes!"); //ตัวตรวจเช็ก ตั้งแต่ตอนคอมไพล์ (ก่อนโปรแกรมจะรันด้วยซ้ำ) ว่าขนาดของ ModelHeader เท่ากับ 40 bytes จริงไหม

    //เปิดไฟล์ Binary
    std::ifstream  file("weights/tiny_qwen_fp32.bin", std::ios::binary);
    if (!file){ //เช็กว่าเปิดไฟล์สำเร็จไหม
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
}

