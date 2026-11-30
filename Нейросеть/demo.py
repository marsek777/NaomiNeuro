"""Quick demo: train on a small built-in code sample, then generate."""

import os
import torch
from tokenizer import BPETokenizer
from model import CodeTransformer

SAMPLE_CODE = '''
def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

def multiply(a, b):
    return a * b

def divide(a, b):
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b

def factorial(n):
    if n <= 1:
        return 1
    return n * factorial(n - 1)

def fibonacci(n):
    if n <= 0:
        return 0
    if n == 1:
        return 1
    return fibonacci(n - 1) + fibonacci(n - 2)

def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False
    return True

def reverse_string(s):
    return s[::-1]

def count_words(text):
    return len(text.split())

def find_max(lst):
    if not lst:
        return None
    max_val = lst[0]
    for item in lst:
        if item > max_val:
            max_val = item
    return max_val

def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr

def binary_search(arr, target):
    left, right = 0, len(arr) - 1
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1

class Calculator:
    def __init__(self):
        self.history = []

    def add(self, a, b):
        result = a + b
        self.history.append(f"{a} + {b} = {result}")
        return result

    def multiply(self, a, b):
        result = a * b
        self.history.append(f"{a} * {b} = {result}")
        return result

    def get_history(self):
        return self.history
'''


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Training tokenizer...")
    tokenizer = BPETokenizer()
    tokenizer.train(SAMPLE_CODE, vocab_size=1024)
    print(f"Vocab size: {tokenizer.vocab_size}")

    print("Preparing dataset...")
    all_ids = tokenizer.encode(SAMPLE_CODE)
    seq_len = 64
    chunks = []
    for i in range(0, len(all_ids) - seq_len):
        chunks.append((all_ids[i : i + seq_len], all_ids[i + 1 : i + seq_len + 1]))
    print(f"Training chunks: {len(chunks)}")

    model = CodeTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=512,
        max_seq_len=seq_len,
    ).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    print("Training...")
    for epoch in range(100):
        model.train()
        total_loss = 0
        for x, y in chunks:
            x_t = torch.tensor([x], dtype=torch.long).to(device)
            y_t = torch.tensor([y], dtype=torch.long).to(device)
            _, loss = model(x_t, y_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1} | Loss: {total_loss/len(chunks):.4f}")

    print("\nGenerating code from prompt 'def':")
    model.eval()
    ids = tokenizer.encode("def")
    idx = torch.tensor([ids], dtype=torch.long).to(device)
    out = model.generate(idx, max_new_tokens=100, temperature=0.6, top_k=20)
    print(tokenizer.decode(out[0].tolist()))

    print("\nGenerating code from prompt 'class':")
    ids = tokenizer.encode("class")
    idx = torch.tensor([ids], dtype=torch.long).to(device)
    out = model.generate(idx, max_new_tokens=100, temperature=0.6, top_k=20)
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
