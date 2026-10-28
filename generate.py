import sys
import torch
import tiktoken
from model import TinyGPT

CHECKPOINT_PATH = "smallgpt_new_checkpoint_v2_fp16.pt"
DEVICE = "cpu" 

# Only used for the untrained (BEFORE) model. Same config the real model was trained with.
DEFAULT_CONFIG = dict(vocab_size=50257, context_length=256,
                      embed_dim=384, num_heads=6, num_layers=6)

encoding = tiktoken.get_encoding("gpt2")


def load_trained_model(path=CHECKPOINT_PATH):
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    model = TinyGPT(**checkpoint["config"])
    state = {k: v.float() for k, v in checkpoint["model_state_dict"].items()}  # fp16 -> fp32
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert missing in ([], ["lm_head.weight"]) and not unexpected, (missing, unexpected)
    model.eval()
    return model


def load_untrained_model(seed=42):
    """Same architecture, random weights, no training."""
    torch.manual_seed(seed)
    model = TinyGPT(**DEFAULT_CONFIG)
    model.eval()
    return model


@torch.no_grad()
def generate(model, prompt, max_new_tokens=100, greedy=True, temperature=0.8, top_k=40):
    token_ids = encoding.encode(prompt)
    assert len(token_ids) > 0, "Prompt must not be empty."
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=DEVICE)

    for _ in range(max_new_tokens):
        context_ids = input_ids[:, -model.context_length:]   # never feed more than the model can hold
        logits = model(context_ids)                           # (1, length, vocab)
        next_logits = logits[:, -1, :]                        # only the last position predicts the next token

        if greedy:
            next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            top_values, _ = torch.topk(next_logits, top_k)
            next_logits[next_logits < top_values[:, -1:]] = float("-inf")
            probabilities = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

        if next_token.item() == encoding.eot_token:          # the model says the story is over
            break
        input_ids = torch.cat([input_ids, next_token], dim=1)

    return encoding.decode(input_ids[0].tolist())


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "smallgpt_new_checkpoint_v2_fp16.pt"
    model = load_untrained_model() if which == "untrained" else load_trained_model(which)

    prompt = "as i was trying to get this girl"
    print(f"Model: {which}\nPrompt: {prompt}\n")
    print("--- Greedy ---")
    print(generate(model, prompt, greedy=True))
    print("\n--- Sampled (temperature 0.8, top-k 40) ---")
    print(generate(model, prompt, greedy=False))
