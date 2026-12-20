from transformers import Qwen2Config, Qwen2ForCausalLM 
import torch
import numpy as np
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

model.eval()
#เตรียม Input Token IDs (แบบ 2 มิติ)
#โมเดลของ HuggingFace บังคับว่า Input ต้องมีมิติ [batch_size, seq_len] เสมอ 
# จึงต้องใส่วงเล็บเหลี่ยมซ้อน 2 ชั้น
token_ids = [1, 15, 42, 7]
input_ids = torch.tensor([token_ids], dtype=torch.long)


#รัน Forward Pass และดึงค่า Checkpoint ของ Token ตัวสุดท้าย
with torch.no_grad(): #ใช้ with torch.no_grad(): เพื่อไม่ให้ PyTorch คำนวณ Gradient
    #แล้วส่ง output_hidden_states=True เข้าไปเพื่อให้มันคืนค่ากลางทางทุกชั้นออกมาด้วย
    out = model(input_ids, output_hidden_states=True)

embed = out.hidden_states[0][0, -1].float().numpy()       # ได้ array ขนาด (64,)
layer0 = out.hidden_states[1][0, -1].float().numpy()      # ได้ array ขนาด (64,)
final_norm = out.hidden_states[-1][0, -1].float().numpy() # ได้ array ขนาด (64,)
logits = out.logits[0, -1].float().numpy()                # ได้ array ขนาด (256,)


#เซฟลงไฟล์ .npz ด้วย np.savez และพิมพ์ผลเช็ก
np.savez(
    "weights/debug_ref.npz",
    token_ids=np.array(token_ids, dtype=np.int32),
    embed=embed,
    layer0=layer0,
    final_norm=final_norm,
    logits=logits,
)

print("Shapes:", embed.shape, layer0.shape, final_norm.shape, logits.shape)
print("First 5 logits:", logits[:5])
print("Top predicted token ID:", int(np.argmax(logits)))