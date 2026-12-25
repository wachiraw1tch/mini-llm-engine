from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM
import argparse
import torch
import struct
import os

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="tiny", help="'tiny' or HuggingFace model ID")
parser.add_argument("--out", type=str, default="weights/tiny_qwen_fp32.bin")
args = parser.parse_args()

# 1. สร้างโมเดลจิ๋ว หรือโหลดโมเดลจริงจาก HuggingFace
if args.model == "tiny":
    torch.manual_seed(42)
    cfg = Qwen2Config(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        vocab_size=256,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg)
else:
    print(f"Loading {args.model}...")
    model = AutoModelForCausalLM.from_pretrained(args.model)
    cfg = model.config
    assert cfg.tie_word_embeddings, "Engine ปัจจุบันรองรับเฉพาะ tie_word_embeddings=True"

model.eval()

# 2. เตรียม Header 40 bytes
rope_theta = float(getattr(cfg, "rope_theta", None) or cfg.rope_parameters["rope_theta"])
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
    float(cfg.rms_norm_eps),
)
assert len(header) == 40


def write_tensor(f, tensor):
    arr = tensor.detach().cpu().float().contiguous().numpy()
    arr.tofile(f)


# 3. เขียน Weight ทั้งหมดลงไฟล์ Binary ตามลำดับ
sd = model.state_dict()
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

os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
with open(args.out, "wb") as f:
    f.write(header)
    write_tensor(f, sd["model.embed_tokens.weight"])
    for i in range(cfg.num_hidden_layers):
        for key in layer_keys:
            write_tensor(f, sd[f"model.layers.{i}.{key}"])
    write_tensor(f, sd["model.norm.weight"])

# 4. ตรวจขนาดไฟล์แบบไดนามิก (ใช้ได้ทั้ง tiny และ Qwen2.5 ตัวจริง)
H = cfg.hidden_size
head_dim = H // cfg.num_attention_heads
kv_dim = cfg.num_key_value_heads * head_dim
I = cfg.intermediate_size
V = cfg.vocab_size
L = cfg.num_hidden_layers

per_layer = (
    H              # input_layernorm
    + H * H + H    # q_proj weight + bias
    + kv_dim * H + kv_dim  # k_proj weight + bias
    + kv_dim * H + kv_dim  # v_proj weight + bias
    + H * H        # o_proj weight
    + H            # post_attention_layernorm
    + 3 * I * H    # gate + up + down
)
expected_bytes = 40 + (V * H + L * per_layer + H) * 4

file_size = os.path.getsize(args.out)
print(f"Exported to {args.out}")
print(f"Filesize: {file_size:,} bytes ({file_size / (1024**2):.2f} MB)")
assert file_size == expected_bytes, f"Mismatch! expected {expected_bytes}, got {file_size}"
print("Size check PASSED!")
