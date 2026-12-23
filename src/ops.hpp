#pragma once
#include<cmath>
#include<cstddef>
#include<iostream>
#include<vector>

inline void rmsnorm(
    float* out,
    const float* x,
    const float* weight,
    std::size_t size,
    float eps
){
    // 1. วนลูป i = 0 ถึง size - 1 หาผลรวมกำลังสอง sum_sq += x[i] * x[i]
    // 2. คำนวณตัวคูณกลับเศษส่วน: float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);
    // 3. วนลูปอีกรอบคำนวณ out[i] = x[i] * inv_rms * weight[i];
    float sum_sq = 0.0f;
    for (std::size_t i = 0; i < size; ++i) {
        sum_sq += x[i] * x[i];
    }

    float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(size) + eps);

    for (std::size_t i = 0; i < size; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

inline void linear(
    float* out,
    const float* x,
    const float* weight,
    const float* bias,
    std::size_t out_dim,
    std::size_t in_dim
){
    // วนลูปแถว r = 0 ถึง out_dim - 1:
    //   1. ตั้งค่าเริ่มต้น float sum = (bias != nullptr) ? bias[r] : 0.0f;
    //   2. ชี้ไปต้นแถวที่ r: const float* w_row = weight + r * in_dim;
    //   3. วนลูปคอลัมน์ c = 0 ถึง in_dim - 1: บวกทบ sum += w_row[c] * x[c];
    //   4. เก็บผลลัพธ์ out[r] = sum;
    for(std::size_t r = 0; r < out_dim; ++r){
        float sum = (bias != nullptr) ? bias[r] : 0.0f;
        const float* w_row = weight + r * in_dim;

        for(std::size_t c = 0; c < in_dim; ++c){
            sum += w_row[c] * x[c];
        }
        out[r] = sum;
    }
}

inline void softmax(float* x, std::size_t size){
    // 1. วนหา max_val โดยเริ่มจาก float max_val = x[0];
    // 2. วนอีกรอบ: x[i] = std::exp(x[i] - max_val); พร้อมบวกทบ sum += x[i];
    // 3. วนรอบสุดท้าย: x[i] /= sum;
    if(size == 0) return;
    float max_val = x[0];
    for(std::size_t i = 0; i < size; ++i){
        if(x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for(std::size_t j = 0; j < size; ++j){
        x[j] = std::exp(x[j] - max_val);
        sum += x[j];
    }
    for(std::size_t k = 0; k < size; ++k){
        x[k] /= sum;
    }
}

inline void swiglu(
    float* out,
    const float* gate,
    const float* up,
    std::size_t size
){
    // วนลูป i = 0 ถึง size - 1:
    //   float g = gate[i];
    //   float silu = g / (1.0f + std::exp(-g));
    //   out[i] = silu * up[i];
    for(std::size_t i = 0; i < size; ++i){
        float g = gate[i];
        float silu = g / (1.0f + std::exp(-g));
        out[i] = silu * up[i];
    }
}

inline void apply_rope(
    float* vec,
    std::size_t num_heads,
    std::size_t head_dim,
    std::size_t pos,
    float rope_theta
){
    std::size_t half = head_dim / 2;
    for(std::size_t h = 0; h < num_heads; ++h){
        float* head = vec + h * head_dim;
        for(std::size_t i = 0; i < half; ++i) {
            float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            float angle = static_cast<float>(pos) * freq;
            float c = std::cos(angle);
            float s = std::sin(angle);
            float x0 = head[i];
            float x1 = head[i + half];
            head[i] = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }
}





