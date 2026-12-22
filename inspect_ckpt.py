import struct, json, os, sys

ckpt_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "jarvis_cuda.ckpt")
if not os.path.exists(ckpt_path):
    sys.exit(f"Checkpoint not found: {ckpt_path}")

with open(ckpt_path, "rb") as f:
    step = struct.unpack("<i", f.read(4))[0]
print("Checkpoint:", ckpt_path)
print("Checkpoint step:", step)

meta_path = ckpt_path + ".meta.json"
if os.path.exists(meta_path):
    meta = json.load(open(meta_path, encoding="utf-8"))
    print("LR used:", meta["config"]["learning_rate"])
    print("Data step:", meta["data_step"])
    print("Masked targets:", meta["config"]["masked_targets"])
    print("Sparse MoE:", meta["config"]["sparse_moe"])
    print("Train tokens so far:", meta["config"]["train_tokens"])
else:
    print("Metadata sidecar not found:", meta_path)
