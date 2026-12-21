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





