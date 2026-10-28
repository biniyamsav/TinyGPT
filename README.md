# TinyGPT: a GPT-style language model trained from scratch

A small decoder-only Transformer built with PyTorch and trained from random initialization on the
TinyStories dataset. Built for the iCog Labs assignment "From ChatGPT to a Tiny GPT".

**Author:** Biniyam Worku Desta

## Summary

| | PC model | Final model (Colab T4 GPU) |
|---|---|---|
| Checkpoint | `smallgpt_checkpoint1.pt` (27 MB) | `smallgpt_new_checkpoint_v2_fp16.pt` (60 MB) |
| Layers / heads / embedding dim | 2 / 4 / 128 | 6 / 6 / 384 |
| Context length | 64 | 256 |
| Parameters | 6,837,888 | 30,044,544 |
| Training stories | 5,000 (1,033,087 tokens) | 500,000 loaded (~100M tokens, estimated); ~33M tokens seen |
| Batch size | 16 | 16 |
| Optimizer | Adam, lr 1e-3 | Adam, lr 3e-4, then cosine decay 2e-4 to 2e-5 |
| Steps | 1,000 | 8,000 (6,000 + 2,000) |
| Final train / validation loss | 3.43 / 3.26 | 1.93 / 1.96 |
| Trained by | `train.py` on my PC (CPU) | Google Colab notebook (see "How the final model was trained") |

## Repository contents

| File | Purpose |
|---|---|
| `tokenizer.py` | tiktoken GPT-2 examples with round-trip and vocabulary-range assertions (Task 1a) |
| `dataset.py` | Loads TinyStories, builds shifted input/target windows and batches, with assertions (Task 1b-1d) |
| `model.py` | The TinyGPT decoder-only Transformer, with shape, parameter-count and causal-mask checks (Task 2) |
| `train.py` | My training loop, run on the small PC config (Task 3a-3b) |
| `generate.py` | Greedy and sampled generation; loads a checkpoint in a fresh process (Task 3c-3d) |
| `app.py`, `index.html` | FastAPI backend and a plain HTML page (Task 4) |
| `smallgpt_checkpoint1.pt` | PC model weights and config |
| `smallgpt_new_checkpoint_v2_fp16.pt` | Final model weights and config (fp16) |

## Setup

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

## Run

Each of the first three scripts runs its own checks and prints a success message.

```
python tokenizer.py     # 6 encode/decode examples, round-trip and ID-range assertions
python dataset.py       # sample batch, shift-by-one and vocabulary assertions
python model.py         # shapes, 30,044,544 parameters, weight sharing, causal check
python train.py         # trains the small PC model, prints losses and before/after samples
```

Generate text from a saved checkpoint (no training, fresh process):

```
python generate.py smallgpt_new_checkpoint_v2_fp16.pt    # final model
python generate.py smallgpt_checkpoint1.pt               # PC model
python generate.py untrained                             # random weights, final-model architecture
```

Each run prints one greedy and one sampled (temperature 0.8, top-k 40) continuation.

### Web app

```
$env:CHECKPOINT="smallgpt_new_checkpoint_v2_fp16.pt"     # PowerShell (bash: export CHECKPOINT=...)
python -m uvicorn app:app
```

Open http://127.0.0.1:8000. The backend loads the checkpoint once at startup. The page sends the prompt
to `POST /generate` as JSON (`prompt`, `max_new_tokens`, `greedy`) and shows the returned text.

## How raw text becomes training examples

1. **Tokenize.** tiktoken's GPT-2 encoding turns each story into integer token IDs (vocabulary of 50,257).
   `encode_ordinary` is used so story text is never treated as a special token.
2. **Join.** All stories are concatenated into one long token stream, with an end-of-text token between
   stories so the model learns where a story ends.
3. **Window.** A random start position is chosen and `context_length` tokens become the input `x`.
   The same window moved one token forward becomes the target `y`. At every position, `y` is the token
   that follows `x`, so one window gives `context_length` next-token predictions.
4. **Batch.** `batch_size` windows are stacked into tensors of shape `(batch, context_length)`.

`torch.randint` excludes its upper bound, so the largest start position still leaves room for the extra
target token and a window can never run past the data. A window may start mid-story and cross into the
next one, and stories are never padded or cut.

Token IDs are labels, not measurements. An ID is just a row number in the vocabulary (for example `" cat"`
and `"cat"` are different entries, and `" cat"`, `" cats"` and `" kitten"` have unrelated IDs).
The model turns an ID into a learned vector with `nn.Embedding`, and the meaning lives in that vector.

## Model architecture

```
token IDs (batch, seq)
  -> token embedding + learned position embedding        (batch, seq, embed_dim)
  -> N x TransformerBlock
       LayerNorm -> causal multi-head self-attention -> residual add
       LayerNorm -> feed-forward (Linear, GELU, Linear, 4x width) -> residual add
  -> final LayerNorm
  -> lm_head (Linear to vocabulary)                      (batch, seq, 50257) logits
```

Design decisions and why:

- **Built from PyTorch components:** `nn.Embedding`, `nn.MultiheadAttention(batch_first=True)`,
  `nn.LayerNorm`, `nn.Linear`. The attention formula is not hand-written.
- **Causal mask:** `torch.triu(..., diagonal=1)` marks future positions as not allowed. Training predicts
  the next token at every position at once, so without the mask a position could read the answer from
  later tokens and would learn to cheat. `model.py` verifies this: changing the last input token does not
  change the logits of any earlier position.
- **Position embeddings:** token embeddings say what a token is, not where it sits, and attention treats
  its inputs as a set. A learned table with one row per position (`context_length` rows) is added to the
  token vectors. This is why input longer than `context_length` raises an error.
- **Residual connections:** each sublayer adds its output to its input, so information and gradients have
  a direct path through the block. The blocks return hidden vectors, not token IDs; only `lm_head` turns
  them into scores.
- **Logits:** `lm_head` gives one score per vocabulary token at every position. During generation only the
  last position's logits are used, because that position predicts the next token.
- **Pre-LayerNorm blocks, GELU, 4x feed-forward width:** standard GPT-style choices.
- **Weight sharing:** `lm_head.weight` reuses `token_embedding.weight`. The embedding table holds
  19.3M of the 30.0M parameters, so sharing avoids storing it twice.
- **Initialization:** weights start from a normal distribution with std 0.02 (biases zero).
- **Configurable:** context length, embedding size, number of heads and number of layers are constructor
  arguments. `embed_dim` must be divisible by `num_heads`, because each head gets `embed_dim / num_heads` dimensions.

## Training

The loop (`train.py`) is written by hand: get a batch, forward pass, cross-entropy loss, `zero_grad`,
`backward`, `step`. `logits` of shape `(batch, seq, vocab)` are flattened to `(batch*seq, vocab)` and the
targets to `(batch*seq)`, because cross-entropy needs one row of scores and one correct ID per prediction.

Validation uses `model.eval()` and `torch.no_grad()` and never updates weights. Each reported loss is the
average over several random batches (10 for the PC model, 20 for the final model), so single values are noisy.

- **Training loss** is measured on text the model learns from. **Validation loss** is measured on held-out
  text it never trained on, so it shows whether the model generalizes rather than memorizes.
- A random model scores about ln(50257) = 10.8.
- Both models were trained from random initialization. No pretrained weights were used.

### How the final model was trained

The final model was trained in a Google Colab notebook on a T4 GPU, **not** with the `train.py` file in this
repository. It uses the same `model.py`, the same data pipeline and the same loop as `train.py`, with these differences:

- the model and each batch are moved to the GPU;
- config: 6 layers, 384 dimensions, 6 heads, context 256;
- 500,000 training and 5,000 validation stories were loaded;
- learning rate 3e-4 and Adam for 6,000 steps at a constant rate, then 2,000 more steps with a cosine
  learning-rate decay from 2e-4 to 2e-5, continuing from the same weights and optimizer.

The notebook code is not included in this repository. To reproduce a model of this size, set `CONFIG` in
`train.py` to the config above and run it on a GPU with the model and batches moved to the device.
The PC model was trained by `train.py` as included.

## Results

### PC model (`train.py`, 1,000 steps)

| Step | Train loss | Val loss |
|---|---|---|
| 1 | 10.64 | 10.62 |
| 100 | 5.61 | 5.42 |
| 300 | 4.39 | 4.26 |
| 500 | 3.98 | 3.84 |
| 700 | 3.57 | 3.64 |
| 1,000 | 3.43 | 3.26 |

Validation loss is slightly below training loss at the end. This is noise (small validation set, only 10
batches per check), not a bug.

### Final model (8,000 steps)

| Step | Train loss | Val loss |
|---|---|---|
| 3,400 | 2.35 | 2.42 |
| 4,900 | 2.17 | 2.24 |
| 6,000 (end of constant-LR phase) | 2.09 | 2.14 |
| 7,000 (1,000 steps into decay) | 2.01 | 2.04 |
| 8,000 (end) | 1.93 | 1.96 |

Validation loss improved throughout and stayed within about 0.05 of training loss, so there was no visible
overfitting. The model saw about 33M tokens (8,000 steps x 16 x 256), roughly a third of the data loaded,
so no text was repeated. The two phases together show that lowering the learning rate late in training
reduced loss from 2.14 to 1.96. The line-to-line bounce in the logs is sampling noise from averaging a few
batches.

Loss values are only comparable between runs on the same dataset. They cannot be compared with models
trained on other text.

## Generated samples

Samples were chosen from a few runs. Failures are included on purpose. Sampled = temperature 0.8, top-k 40.
Some samples end mid-sentence because they reached the `max_new_tokens` limit, not because of a model failure.

### Before training (random weights)

- PC model, greedy, prompt "Once upon a time i was laughing":
  `BUSBUSBUSBUSititititit Rebell Rebell Rebell Rebell ...`
- Final-model architecture, greedy, prompt "as i was trying to get this girl":
  `comprehens comprehensautomaticautomaticautomatic PART PART PART PART ...`

### After training: final model

**1. Greedy, "Tom and his dog went to the park."** (good)
> Tom and his dog went to the park. They saw a big tree with a hole in it. Tom said, "Let's go inside the hole and see what's there."
> Tom and his dog went inside the hole. They saw a lot of things. They saw a ball, a doll, a ball, and a book. They also saw a big dog. The dog was friendly and wagged its tail. Tom and his dog were happy. They played with the ball and the book. They had a lot of fun.

**2. Sampled, "Once upon a time"** (via the web app, 100 tokens)
> Once upon a time, there was a nice little frog named Pete. Pete loved to crawl around in the grass, but he was also very shy. One day, Pete decided to wander to the nearby pond. He hopped, and when he opened the big pond, Pete saw lots of fish swimming around.
> Pete was determined to get closer to the pond and see what the fish was doing. He tried to swim, but the fish was faster. He tried to swim as fast as he could to catch the

**3. Greedy, "Lily and her mom baked a cake."** (failure: contradicts itself)
> Lily and her mom baked a cake. They put it in the oven and waited for it to bake. They waited and waited.
> When the cake was done, they took it out and let it cool. They took a bite and smiled. It was the best cake ever.
> They took a bite and made a face. It was not yummy. It was bitter and bitter. They spit it out and said, "Yuck! This is not yummy. This is bad."

**4. Sampled, "Tom and his dog went to the park."** (failure: new character appears)
> Tom and his dog went to the park. They saw the big hill. They wanted to climb the hill. They held hands and ran up the hill.
> "Tom, wait!" Lily shouted. "We can do it!"
> But Tom did not listen. He climbed very fast. [...] He slipped and fell. He hit his head. He cried out loud.

### Same prompt, both models: "as i was trying to get this girl"

| | Greedy |
|---|---|
| PC model (6.8M) | "...She was so happy to be so happy. She said, "I don't want to play with it." The little girl was so happy to be careful. ... She was so happy to have a long day. She was so happy to have a long day." (loops, phrases without sense) |
| Final model (30M) | "...She was so excited to see the potato. The potato was so excited to see the potato. She quickly ran to the potato and grabbed it. ..." (fluent, but fixates on one word and the pronoun stops matching the subject) |

What the samples show: the final model writes grammatical sentences, dialogue with correct punctuation, and
stories that end on their own (it predicts the end-of-text token). Its errors are about consistency, not
grammar: it repeats under greedy decoding, contradicts itself ("best cake ever", then "bitter"), and
introduces characters or names that were never mentioned. The PC model's text is much weaker, which shows
the effect of model size, data and training time.

## Limitations

The final model has 30M parameters, was trained for 8,000 steps on TinyStories, and has a 256-token context
window. It writes grammatical sentences and short dialogue, but it loses track of characters and goals over
longer passages: new characters appear, names swap, and events contradict each other. Greedy decoding
often repeats itself, and sampling trades that repetition for occasional nonsense phrases ("opened the big
pond"). It only knows simple children's-story language, so it cannot answer factual questions or write code,
and it ignores instructions because it only predicts the next token. It forgets anything older than 256
tokens. Validation loss was still falling slowly when training stopped. Quality was judged by reading a
small number of samples plus loss, not by a systematic benchmark, and the loss cannot be compared with
models trained on other datasets. The PC model is much weaker still (6.8M parameters, 1,000 steps).

## What I would improve

With more compute I would train for many more steps with a larger effective batch size, using all of the
loaded data instead of a third of it, and with a learning-rate warmup and decay schedule from the start
rather than adding decay at the end. Mixed precision (fp16) would speed up training, and gradient clipping
would improve stability. A larger model and a longer context window would help with long-range
consistency. I would add repetition control to sampling, evaluate on more validation batches for less noisy
loss numbers, and compare against a held-out set of fixed prompts so samples are not hand-picked.

## Notes on the checkpoints

- A checkpoint contains `model_state_dict` and `config`. `generate.py` rebuilds the model from the saved
  config, loads the weights, switches to eval mode and generates, with no training code involved.
- The final model was originally saved in fp32 (197 MB), above GitHub's 100 MB file limit. The shipped copy
  was made with a one-off script (not included): it drops the duplicate `lm_head.weight` (tied to
  `token_embedding.weight`) and stores the rest in fp16 (60 MB). Against the original, the maximum logit
  difference was 0.0033 and the next-token prediction was identical. `generate.py` converts the weights
  back to fp32 on load.