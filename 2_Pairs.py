# STEP 2: Input -> Target pairs (sliding window)

text = "hello world, this is a tiny language model example"

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

def encode(s):
 return [char_to_idx[c] for c in s]

def decode(tokens):
 return ''.join([idx_to_char[t] for t in tokens])

# 👉 block_size = how many characters the model looks at, at once, to predict the next one
block_size = 8

# Encode the entire text into numbers
data = encode(text)

# Take just ONE example window to understand the concept
x = data[0 : block_size] # input: first 8 characters
y = data[1 : block_size + 1] # target: same window, shifted by 1

print("Full text:", text)
print("Encoded data (first 20 tokens):", data[:20])

print("\n--- One training example ---")
print("Input (numbers):", x)
print("Target (numbers):", y)
print("Input (as text):", decode(x))
print("Target (as text):", decode(y))

# ---- See it CHARACTER BY CHARACTER (this is the important part) ----
print("\n--- Step by step, what the model actually learns ---")
for t in range(block_size):
 context = x[0 : t + 1] # everything seen SO FAR
 target = y[t] # the very next character it should predict
 print(f"When input is {decode(context)!r:12} -> predict next: {decode([target])!r}")