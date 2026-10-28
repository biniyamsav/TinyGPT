import os
import torch
from model import TinyGPT

FILES = ["smallgpt_checkpoint1.pt", "smallgpt_new_checkpoint_v2.pt"]
LIMIT_MB = 90   # GitHub rejects files over 100 MB

for path in FILES:
    size_mb = os.path.getsize(path) / 1e6
    print(f"\n{path}: {size_mb:.1f} MB")
    if size_mb <= LIMIT_MB:
        print("  small enough, no copy needed")
        continue

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    config = ckpt["config"]
    original_state = ckpt["model_state_dict"]

    # Shrink: drop the duplicate tied weight, then store in fp16.
    small = {k: v.half() for k, v in original_state.items() if k != "lm_head.weight"}
    out_path = path.replace(".pt", "_fp16.pt")
    torch.save({"model_state_dict": small, "config": config}, out_path)
    print(f"  saved {out_path}: {os.path.getsize(out_path) / 1e6:.1f} MB")

    # Verify: original and shrunk copy should give almost the same logits.
    original = TinyGPT(**config)
    original.load_state_dict(original_state)
    original.eval()

    shrunk = TinyGPT(**config)
    shrunk.load_state_dict({k: v.float() for k, v in small.items()}, strict=False)
    shrunk.eval()

    x = torch.randint(0, config["vocab_size"], (1, 32))
    with torch.no_grad():
        a, b = original(x), shrunk(x)
    print("  max logit difference:", (a - b).abs().max().item())
    print("  same next-token pick:", a[0, -1].argmax().item() == b[0, -1].argmax().item())