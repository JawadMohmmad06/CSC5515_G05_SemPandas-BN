"""Convert the PEFT QLoRA adapter (adapter_model.safetensors) into a llama.cpp GGUF LoRA adapter.

Self-contained (numpy only): reads safetensors, writes GGUF v3 with
general.type=adapter, adapter.type=lora, adapter.lora.alpha, and tensors named
blk.<i>.<attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down>.weight.lora_<a|b>.

Usage: python lora_to_gguf.py <adapter_dir> <out.gguf>
"""
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

MAP = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
       "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
       "mlp.down_proj": "ffn_down"}
PAT = re.compile(r"base_model\.model\.model\.layers\.(\d+)\.(.+)\.lora_([AB])\.weight$")
ALIGN = 32
GGUF_U32, GGUF_F32, GGUF_STR = 4, 6, 8
GGML_F32 = 0


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        base = 8 + n
        out = {}
        for name, info in header.items():
            assert info["dtype"] == "F32", f"{name}: expected F32, got {info['dtype']}"
            s, e = info["data_offsets"]
            f.seek(base + s)
            out[name] = np.frombuffer(f.read(e - s), dtype="<f4").reshape(info["shape"])
    return out


def gstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv(key, vtype, value):
    body = gstr(key) + struct.pack("<I", vtype)
    if vtype == GGUF_STR:
        return body + gstr(value)
    if vtype == GGUF_F32:
        return body + struct.pack("<f", value)
    return body + struct.pack("<I", value)


def main(adapter_dir, out_path):
    adapter_dir = Path(adapter_dir)
    cfg = json.load(open(adapter_dir / "adapter_config.json"))
    tensors = read_safetensors(adapter_dir / "adapter_model.safetensors")
    named = []
    for name, arr in sorted(tensors.items()):
        m = PAT.match(name)
        assert m and m.group(2) in MAP, f"unexpected tensor {name}"
        named.append((f"blk.{m.group(1)}.{MAP[m.group(2)]}.weight.lora_{m.group(3).lower()}",
                      np.ascontiguousarray(arr, dtype="<f4")))

    kvs = [kv("general.architecture", GGUF_STR, "qwen2"),
           kv("general.type", GGUF_STR, "adapter"),
           kv("general.name", GGUF_STR, "SemPandas-BN QLoRA adapter"),
           kv("general.alignment", GGUF_U32, ALIGN),
           kv("adapter.type", GGUF_STR, "lora"),
           kv("adapter.lora.alpha", GGUF_F32, float(cfg["lora_alpha"]))]

    infos, offset = [], 0
    for name, arr in named:
        dims = list(reversed(arr.shape))  # GGUF stores ne[0] = innermost dimension
        infos.append(gstr(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
                     + struct.pack("<I", GGML_F32) + struct.pack("<Q", offset))
        offset += -(-arr.nbytes // ALIGN) * ALIGN

    with open(out_path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(named)) + struct.pack("<Q", len(kvs)))
        for k in kvs:
            f.write(k)
        for i in infos:
            f.write(i)
        f.write(b"\0" * (-f.tell() % ALIGN))
        for _, arr in named:
            f.write(arr.tobytes())
            f.write(b"\0" * (-arr.nbytes % ALIGN))
    print(f"wrote {len(named)} LoRA tensors (r={cfg['r']}, alpha={cfg['lora_alpha']}) -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
