import torch
import tiktoken
from datasets import load_dataset

CONTEXT_LENGTH = 256  # same as the trained model

encoding = tiktoken.get_encoding("gpt2")


def load_tokens(split, num_stories):
    """Download/load one TinyStories split and turn the first num_stories into one long tensor of token IDs."""
    stories = load_dataset("roneneldan/TinyStories", split=split)
 #datatype of stories is just like a table with a column called text
    texts = stories.select(range(num_stories))["text"]

    token_ids = []
    for text in texts:
        token_ids.extend(encoding.encode_ordinary(text))
        token_ids.append(encoding.eot_token)  # marks where one story ends
#encode(): Converts text into token IDs and recognizes special-token strings according to its rules.
#encode_ordinary(): Converts text into token IDs but treats special-token strings as ordinary text.
    return torch.tensor(token_ids, dtype=torch.long)


def get_sequence(data, start, context_length=CONTEXT_LENGTH):
    """One training example: input = tokens start..start+L-1, target = the same window shifted one token right."""
    assert start >= 0
    assert start + context_length + 1 <= len(data), "sequence would run past the data"
    x = data[start : start + context_length]
    y = data[start + 1 : start + context_length + 1]
    return x, y


def get_batch(data, batch_size, context_length=CONTEXT_LENGTH):
    """Pick batch_size random windows and stack them into (batch, context) tensors."""
    starts = torch.randint(0, len(data) - context_length, (batch_size,)).tolist()
    #That’s why the arithmetic lands exactly on len(data) and never above it.
    #tensor([12, 45, 7, 83]) example 
    pairs = [get_sequence(data, s, context_length) for s in starts]
    x = torch.stack([p[0] for p in pairs])
    y = torch.stack([p[1] for p in pairs])
    return x, y


if __name__ == "__main__":
    val_tokens = load_tokens("validation", 200)
    x, y = get_batch(val_tokens, batch_size=4)

    print("Tokens loaded:", len(val_tokens))
    print("x shape:", x.shape, "| y shape:", y.shape)
    print("x[0][:8]:", x[0][:8].tolist())
    print("y[0][:8]:", y[0][:8].tolist())

    # Check 1: shapes are correct
    assert x.shape == (4, CONTEXT_LENGTH) and y.shape == (4, CONTEXT_LENGTH)

    # Check 2: target is the input shifted by exactly one token
    assert torch.equal(x[:, 1:], y[:, :-1])

    # Check 3: every token ID is inside the GPT-2 vocabulary
    assert val_tokens.min() >= 0 and val_tokens.max() < encoding.n_vocab

    print("All dataset checks passed.")