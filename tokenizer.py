import tiktoken

encoding = tiktoken.get_encoding("gpt2")

sentences = [
    "The dog chased the ball.",
    "Once upon a time, there was a little girl named Lily.",
    "She loved to play in the garden with her cat.",
    "Tom said, \"Let's go to the park!\"",
    "The sun was bright, and the birds were singing.",
    "Unbelievably, the tiny robot learned to dance.",
]

print("=== Encode / decode examples ===")
for text in sentences:
    token_ids = encoding.encode(text)
    decoded = encoding.decode(token_ids)

    assert decoded == text, "round trip failed"          # encode then decode must give back the same text
    assert all(0 <= t < encoding.n_vocab for t in token_ids)  # every ID must be a valid vocabulary entry

    print(f"\nText:    {text}")
    print(f"IDs:     {token_ids}")
    print(f"Pieces:  {[encoding.decode([t]) for t in token_ids]}")
    print(f"Decoded: {decoded}")

print("\n=== IDs are labels, not meaningful numbers ===")
for word in ["cat", " cat", " cats", " dog", " kitten", " car"]:
    print(f"{word!r:10} -> {encoding.encode(word)}")

print("\nVocabulary size:", encoding.n_vocab)
print("End-of-text token ID:", encoding.eot_token)
print("\nAll tokenizer checks passed.")