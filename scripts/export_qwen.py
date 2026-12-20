from transformers import Qwen2Config, Qwen2ForCausalLM
import torch
import struct
import os

torch.manual_seed(42)

#สร้างโมเดล Tiny-Qwen จำลอง
cfg = Qwen2Config(   #กำหนดขนาดทุกมิติของโมเดลจิ๋ว
    hidden_size=64,  #เวกเตอร์ขนาด 64
    num_hidden_layers=2, #มี 2 ชั้น
    num_attention_heads=4, #มี Query 4 หัว
    num_key_value_heads=2, #แชร์ Key/Value 2 หัว
    intermediate_size=128, #ชั้น MLP ขยายเป็น 128
    vocab_size=256, #คลังคำศัพท์ 256 คำ
    tie_word_embeddings=True
)
#สั่งสร้างตัวโมเดลจริงขึ้นใน RAM ตามพิมพ์เขียว cfg 
# โดย PyTorch จะสุ่มค่า Weight เริ่มต้นยัดใส่ทุกชั้นให้โดยอัตโนมัติ
model = Qwen2ForCausalLM(cfg) 


#ดึงค่าฐานความถี่ของ RoPE ออกมาอย่างปลอดภัย — ใช้ getattr 
# เช็กก่อนว่า cfg มีฟิลด์ rope_theta ตรง ๆ ไหม ถ้าไม่มี (None) ค่อยไปหยิบจาก dict
rope_theta = getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"]

#แปลงข้อมูล 10 ค่าให้เป็นก้อนไบต์ดิบ (bytes) เรียงติดกันตาม Format
header = struct.pack(
    "<4s7i2f", 
    b"QWEN",
    1,
    cfg.hidden_size,
    cfg.num_hidden_layers,
    cfg.num_attention_heads,
    cfg.num_key_value_heads,
    cfg.intermediate_size,
    cfg.vocab_size,
    rope_theta,
    cfg.rms_norm_eps
)
assert len(header) == 40

#ฟังก์ชันช่วยเขียน Tensor ลงไฟล์
#.detach(): ตัด Tensor ออกจากระบบคำนวณ Gradient ของ PyTorch (เราแค่จะเซฟค่า ไม่ได้เทรน)
#.cpu(): ย้ายข้อมูลมาไว้บน RAM ปกติ (เผื่ออนาคตโมเดลอยู่บน GPU)
#.float(): บังคับแปลงชนิดตัวเลขให้เป็น float32 (ตัวละ 4 bytes) เสมอ
#.contiguous(): บังคับให้ข้อมูลเรียงต่อกันเป็นแถวตรง ๆ ใน Memory จริง ๆ (Row-Major) ป้องกันข้อมูลเรียงสลับแกนเวลาส่งไปให้ C++
#.numpy(): แปลง PyTorch Tensor เป็น NumPy array
#arr.tofile(f): เทข้อมูล float32 ดิบ ๆ ทั้งก้อนลงไปต่อท้ายไฟล์ f โดยไม่มีกรอบหรือ metadata อะไรมาคั่น
def write_tensor(f, tensor):
    arr = tensor.detach().cpu().float().contiguous().numpy()
    arr.tofile(f)

#ดึง Weight ทั้งหมดมาเรียงเขียนลงไฟล์ Binary
#ดึง Dictionary ที่เก็บ Weight ทุกก้อนในโมเดลออกมา โดยมี Key เป็นชื่อชั้น และ Value เป็น Tensor
sd = model.state_dict()

#ลิสต์ชื่อ 12 ก้อนที่ซ้ำกันในทุก Transformer Layer เพื่อไม่ให้ต้องเขียนคำสั่งซ้ำ ๆ และล็อกลำดับการเรียงให้เป๊ะ
layer_keys = [
    "input_layernorm.weight",
    "self_attn.q_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.weight",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.weight",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.weight",
    "post_attention_layernorm.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]

#เปิดไฟล์โหมด Write Binary (wb) และปิดไฟล์ให้อัตโนมัติเมื่อจบย่อหน้า
with open("weights/tiny_qwen_fp32.bin", "wb") as f:
    f.write(header)
    write_tensor(f, sd["model.embed_tokens.weight"])
    for i in range(cfg.num_hidden_layers):
        for key in layer_keys:
            write_tensor(f, sd[f"model.layers.{i}.{key}"])
    write_tensor(f, sd["model.norm.weight"])

file_size = os.path.getsize("weights/tiny_qwen_fp32.bin")
print(f"Exported! Filesize: {file_size} bytes")

assert file_size == 362792




