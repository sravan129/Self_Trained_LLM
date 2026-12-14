import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import tkinter as tk
from tkinter import filedialog

# =========================================================
# STEP 1: LET USER PICK A TEXT FILE (file dialog, no hardcoded path)
# =========================================================
print("A file selection window will open — please choose your .txt file.")

root = tk.Tk()
root.withdraw()  # hide the empty tkinter window, only show the file dialog
root.attributes('-topmost', True)  # make sure dialog appears on top

file_path = filedialog.askopenfilename(
    title="Select a text file to train on",
    filetypes=[("Text files", "*.txt"), ("All files", "*.*")]
)

root.destroy()

if not file_path:
    raise SystemExit("No file selected. Exiting.")

print(f"Selected file: {file_path}")

max_chars = 20000  # start with a manageable chunk; increase later once it works

with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
    text = f.read()[:max_chars]

if len(text.strip()) == 0:
    raise ValueError("The selected file appears to be empty.")

# =========================================================
# CONFIG
# =========================================================
block_size = 32
embedding_dim = 32
num_heads = 4
learning_rate = 3e-3
training_steps = 500
batch_size = 16
eval_interval = 100

# =========================================================
# TOKENIZATION
# =========================================================
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}


def encode(s):
    return [char_to_idx[c] for c in s]


def decode(tokens):
    return ''.join([idx_to_char[t] for t in tokens])


data = torch.tensor(encode(text), dtype=torch.long)

print("Text length:", len(text))
print("Vocab size:", vocab_size)

if len(data) <= block_size:
    raise ValueError(
        f"Text too short ({len(data)} chars) for block_size={block_size}. "
        f"Pick a longer file or lower block_size."
    )

# =========================================================
# TRAIN / VALIDATION SPLIT
# =========================================================
split_point = int(0.9 * len(data))
train_data = data[:split_point]
val_data = data[split_point:]

print(f"Train size: {len(train_data)} | Validation size: {len(val_data)}")

if embedding_dim % num_heads != 0:
    raise ValueError(
        f"embedding_dim ({embedding_dim}) must be divisible by num_heads ({num_heads})"
    )


# =========================================================
# MODEL
# =========================================================
class SelfAttentionHead(nn.Module):
    def __init__(self, embedding_dim, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(embedding_dim, head_size, bias=False)
        self.query = nn.Linear(embedding_dim, head_size, bias=False)
        self.value = nn.Linear(embedding_dim, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        scores = q @ k.transpose(-2, -1) / (k.shape[-1] ** 0.5)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, embedding_dim, block_size):
        super().__init__()
        head_size = embedding_dim // num_heads
        self.heads = nn.ModuleList([
            SelfAttentionHead(embedding_dim, head_size, block_size)
            for _ in range(num_heads)
        ])
        self.proj = nn.Linear(head_size * num_heads, embedding_dim)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)


class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.ReLU(),
            nn.Linear(4 * embedding_dim, embedding_dim),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()
        self.attention = MultiHeadAttention(num_heads, embedding_dim, block_size)
        self.feed_forward = FeedForward(embedding_dim)
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embedding_dim, block_size, num_heads=4):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding_table = nn.Embedding(block_size, embedding_dim)
        self.block = Block(embedding_dim, num_heads, block_size)
        self.ln_final = nn.LayerNorm(embedding_dim)
        self.lm_head = nn.Linear(embedding_dim, vocab_size)
        self.block_size = block_size

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T))
        x = tok_emb + pos_emb
        x = self.block(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx


model = MiniGPT(vocab_size, embedding_dim, block_size, num_heads=num_heads)
print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters())}")


# =========================================================
# BATCH SAMPLING
# =========================================================
def get_batch(split):
    source = train_data if split == "train" else val_data
    max_start = len(source) - block_size - 1
    ix = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([source[i:i + block_size] for i in ix])
    y = torch.stack([source[i + 1:i + block_size + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ["train", "val"]:
        losses = torch.zeros(20)
        for k in range(20):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# =========================================================
# TRAINING
# =========================================================
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print("\n" + "=" * 60)
print("TRAINING")
print("=" * 60)

for step in range(training_steps):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % eval_interval == 0 or step == training_steps - 1:
        losses = estimate_loss()
        print(f"Step {step:5} | Train loss: {losses['train']:.4f} | Val loss: {losses['val']:.4f}")

# =========================================================
# GENERATION
# =========================================================
print("\n" + "=" * 60)
print("GENERATION")
print("=" * 60)

seed_text = text[0]
seed_idx = torch.tensor([encode(seed_text)], dtype=torch.long)

for temp in [0.7, 1.0, 1.3]:
    result = model.generate(seed_idx, max_new_tokens=200, temperature=temp)
    print(f"\n--- Temperature {temp} ---")
    print(decode(result[0].tolist()))

torch.save({
    "model": model.state_dict(),
    "chars": chars,
    "block_size": block_size,
    "embedding_dim": embedding_dim,
    "num_heads": num_heads,
}, "my_model.pt")
print("Model saved to my_model.pt")