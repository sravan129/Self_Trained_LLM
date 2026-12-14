# STEP 1: Tokenization (Text → Numbers)

# 👉 This is the ONLY thing you define/change
text = "hello world, this is a tiny language model example"

# 1. Find all unique characters in the text
chars = sorted(list(set(text)))
vocab_size = len(chars)

# 2. Create two lookup dictionaries
char_to_idx = {ch: i for i, ch in enumerate(chars)} # character -> number
idx_to_char = {i: ch for i, ch in enumerate(chars)} # number -> character

# 3. Functions to convert between text and numbers
def encode(s):
 return [char_to_idx[c] for c in s]

def decode(tokens):
 return ''.join([idx_to_char[t] for t in tokens])

# 4. Test it out
print("Original text length:", len(text))
print("Unique characters found:", chars)
print("Vocab size:", vocab_size)

test_word = "hello"
encoded = encode(test_word)
decoded = decode(encoded)

print("\nTest word: ", test_word)
print("Encoded (numbers):", encoded)
print("Decoded (back to text):", decoded)