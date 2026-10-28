import torch
import torch.nn as nn

from dataset import load_tokens, get_batch
from model import TinyGPT
from generate import generate

# Small config so this runs on a laptop CPU
CONFIG = dict(embed_dim=128, num_heads=4, num_layers=2, context_length=64)

TRAIN_STORIES = 5000
VAL_STORIES = 500
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
MAX_STEPS = 1000
EVAL_INTERVAL = 100
EVAL_BATCHES = 10
OUTPUT_PATH = "smallgpt_checkpoint1.pt"   # separate file: never overwrites the Colab checkpoint

torch.manual_seed(42)
CTX = CONFIG["context_length"]

train_tokens = load_tokens("train", TRAIN_STORIES)
val_tokens = load_tokens("validation", VAL_STORIES)
print(f"Train tokens: {len(train_tokens):,} | Val tokens: {len(val_tokens):,}")

model = TinyGPT(**CONFIG)                       # random weights, nothing pretrained
print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
#Backpropagation (loss.backward()) calculates the gradients, telling us how changing each parameter affects the loss.
#Adam (optimizer.step()) uses those gradients to update the parameters in a direction that should reduce the loss.
loss_fn = nn.CrossEntropyLoss()



def compute_loss(x, y):
    logits = model(x)                                         # (batch, context, vocab)
    return loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
   #this changes the 3d vector in to 2d and calculate the loss by taking log of the probablity assigned to the correct answer 



@torch.no_grad() #prevents PyTorch from calculating gradients during evaluation.
def estimate_loss(data):
    model.eval() #switches the model to evaluation mode.
    total = 0.0
    for _ in range(EVAL_BATCHES):
        x, y = get_batch(data, BATCH_SIZE, CTX)
        total += compute_loss(x, y).item()
    model.train()
    return total / EVAL_BATCHES


PROMPT = "Once upon a time i was laughing "
model.eval()
print("\nBEFORE training (greedy):\n" + generate(model, PROMPT, max_new_tokens=40, greedy=True))
#greedy=True tells the generator to always choose the token with the highest predicted score as the next token.
model.train()

print()
for step in range(1, MAX_STEPS + 1):#Because range() excludes the ending number.
    x, y = get_batch(train_tokens, BATCH_SIZE, CTX)   # 1. get a batch
    loss = compute_loss(x, y)                          # 2. forward pass + loss
    optimizer.zero_grad()                              # 3. clear old gradients
    loss.backward()                                    # 4. compute new gradients
    optimizer.step()                                   # 5. update the weights

    if step == 1 or step % EVAL_INTERVAL == 0:
        print(f"Step {step}/{MAX_STEPS} | train {estimate_loss(train_tokens):.4f} "
              f"| val {estimate_loss(val_tokens):.4f}")

torch.save({"model_state_dict": model.state_dict(), "config": CONFIG}, OUTPUT_PATH)
print(f"\nSaved {OUTPUT_PATH}")

model.eval()
print("\nAFTER training (greedy):\n" + generate(model, PROMPT, max_new_tokens=40, greedy=True))