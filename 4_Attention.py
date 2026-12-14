import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================================================
# STEP 1: Tokenization
# =========================================================
text = "hello world, this is a tiny language model example"
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

def encode(s):
 return [char_to_idx[c] for c in s]

def decode(tokens):
 return ''.join([idx_to_char[t] for t in tokens])

# =========================================================
# STEP 2: Input window
# =========================================================
block_size = 8
data = encode(text)
x = torch.tensor(data[0:block_size])

# =========================================================
# STEP 3 + 4: Token + Position Embeddings
# =========================================================
embedding_dim = 4
token_embedding_table = nn.Embedding(vocab_size, embedding_dim)
position_embedding_table = nn.Embedding(block_size, embedding_dim)

token_emb = token_embedding_table(x)
pos_emb = position_embedding_table(torch.arange(block_size))
combined = token_emb + pos_emb # shape: (block_size, embedding_dim)

print("=" * 60)
print("Input to Self-Attention (token + position embeddings)")
print("=" * 60)
print("Input window (text):", decode(x.tolist()))
print("Combined shape:", combined.shape)

# =========================================================
# STEP 5: Self-Attention
# =========================================================
head_size = 4 # size of Query/Key/Value vectors (can differ from embedding_dim)

key_layer = nn.Linear(embedding_dim, head_size, bias=False)
query_layer = nn.Linear(embedding_dim, head_size, bias=False)
value_layer = nn.Linear(embedding_dim, head_size, bias=False)

# 1. Create Query, Key, Value for every token
k = key_layer(combined) # shape: (block_size, head_size)
q = query_layer(combined) # shape: (block_size, head_size)
v = value_layer(combined) # shape: (block_size, head_size)

print("\n--- Step 1: Query, Key, Value created for each token ---")
print("Query shape:", q.shape)
print("Key shape: ", k.shape)
print("Value shape:", v.shape)

# 2. Compare every Query to every Key (dot product) -> raw attention scores
attention_scores = q @ k.transpose(-2, -1) # shape: (block_size, block_size)
attention_scores = attention_scores / (head_size ** 0.5) # scale for stability

print("\n--- Step 2: Raw attention scores (before masking) ---")
print("Shape:", attention_scores.shape, "(rows=queries, cols=keys)")
print(attention_scores)

# 3. Apply causal mask -- block attention to FUTURE tokens
mask = torch.tril(torch.ones(block_size, block_size)) # lower-triangular matrix of 1s
masked_scores = attention_scores.masked_fill(mask == 0, float('-inf'))

print("\n--- Step 3: Causal mask (1 = allowed to look, 0 = blocked) ---")
print(mask)
print("\nMasked attention scores (blocked positions become -inf):")
print(masked_scores)

# 4. Softmax -> turn scores into probabilities (each row sums to 1)
attention_weights = F.softmax(masked_scores, dim=-1)

print("\n--- Step 4: Attention weights after softmax (each row sums to 1) ---")
print(attention_weights)

# 5. Weighted sum of Values -> final context-aware output
output = attention_weights @ v

print("\n--- Step 5: Final self-attention output (context-aware vectors) ---")
print("Shape:", output.shape)
for i, (ch, vec) in enumerate(zip(decode(x.tolist()), output)):
 print(f" pos {i}, char '{ch}' -> {vec.tolist()}")

# =========================================================
# Interpreting the attention weights for one specific token
# =========================================================
print("\n" + "=" * 60)
print("Interpreting attention: what does 'o' at position 7 look at?")
print("=" * 60)
last_token_weights = attention_weights[7] # last position's attention row
for i, (ch, weight) in enumerate(zip(decode(x.tolist()), last_token_weights)):
 print(f" attends to pos {i} ('{ch}') -> weight: {weight.item():.4f}")