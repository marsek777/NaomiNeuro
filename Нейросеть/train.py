import os
import glob
import torch
from torch.utils.data import Dataset, DataLoader

from tokenizer import BPETokenizer
from model import CodeTransformer


class CodeDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_seq_len=512, overlap=64):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.chunks = []

        if os.path.isfile(data_path):
            with open(data_path, "r", encoding="utf-8") as f:
                text = f.read()
            ids = tokenizer.encode(text)
            self._chunk(ids, overlap)
        elif os.path.isdir(data_path):
            extensions = ["*.py", "*.js", "*.ts", "*.java", "*.cpp", "*.c", "*.cs", "*.go", "*.rs"]
            files = []
            for ext in extensions:
                files.extend(glob.glob(os.path.join(data_path, "**", ext), recursive=True))
            print(f"Found {len(files)} code files")
            for fp in files:
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        text = f.read()
                    ids = tokenizer.encode(text)
                    self._chunk(ids, overlap)
                except Exception:
                    continue

    def _chunk(self, ids, overlap):
        step = self.max_seq_len - overlap
        for i in range(0, len(ids) - self.max_seq_len, step):
            self.chunks.append(ids[i : i + self.max_seq_len + 1])

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        chunk = self.chunks[idx]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def train(
    data_path="data/",
    output_dir="checkpoints/",
    vocab_size=4096,
    d_model=512,
    n_heads=8,
    n_layers=6,
    d_ff=2048,
    max_seq_len=512,
    batch_size=8,
    epochs=10,
    lr=3e-4,
    warmup_steps=1000,
    device="auto",
):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(output_dir, exist_ok=True)

    print("Loading data and training tokenizer...")
    if os.path.isfile(data_path):
        with open(data_path, "r", encoding="utf-8") as f:
            corpus = f.read()
    else:
        corpus = ""
        extensions = ["*.py", "*.js", "*.ts", "*.java", "*.cpp", "*.c", "*.cs", "*.go", "*.rs"]
        for ext in extensions:
            for fp in glob.glob(os.path.join(data_path, "**", ext), recursive=True):
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                        corpus += f.read() + "\n"
                except Exception:
                    continue

    if not corpus.strip():
        print("ERROR: No data found! Put code files in data/ directory or specify a file.")
        return

    print(f"Corpus size: {len(corpus)} characters")
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=vocab_size, verbose=True)
    tokenizer.save(os.path.join(output_dir, "tokenizer.json"))
    print(f"Tokenizer trained: {tokenizer.vocab_size} tokens")

    print("Creating dataset...")
    dataset = CodeDataset(data_path, tokenizer, max_seq_len=max_seq_len)
    print(f"Dataset: {len(dataset)} chunks")
    if len(dataset) == 0:
        print("ERROR: Dataset is empty. Need more data.")
        return

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    model = CodeTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    def get_lr(step):
        if step < warmup_steps:
            return step / warmup_steps
        return 1.0

    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    print("Starting training...")
    global_step = 0
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0

        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)

            lr_scale = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = lr * lr_scale

            with torch.amp.autocast(device_type=device, enabled=(device == "cuda")):
                logits, loss = model(x, y)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1
            global_step += 1

            if batch_idx % 50 == 0:
                print(f"  Epoch {epoch+1}/{epochs} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f} | LR: {lr*lr_scale:.6f}")

        avg_loss = total_loss / n_batches
        print(f"Epoch {epoch+1}/{epochs} complete | Avg Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "loss": avg_loss,
                    "config": {
                        "vocab_size": tokenizer.vocab_size,
                        "d_model": d_model,
                        "n_heads": n_heads,
                        "n_layers": n_layers,
                        "d_ff": d_ff,
                        "max_seq_len": max_seq_len,
                    },
                },
                os.path.join(output_dir, "best_model.pt"),
            )
            print(f"  -> New best model saved (loss: {avg_loss:.4f})")

        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "loss": avg_loss,
            },
            os.path.join(output_dir, f"checkpoint_epoch_{epoch+1}.pt"),
        )

    print(f"\nTraining complete! Best loss: {best_loss:.4f}")
    print(f"Model saved to {output_dir}")


if __name__ == "__main__":
    train()
