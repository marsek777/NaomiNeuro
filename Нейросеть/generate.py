import os
import torch
from tokenizer import CodeTokenizer
from models.model import CodeTransformer


def load_model(checkpoint_path, tokenizer_path, device="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = CodeTokenizer.load(tokenizer_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = {
        "vocab_size": checkpoint.get("vocab_size", len(tokenizer)),
        "d_model": checkpoint.get("d_model", 256),
        "n_heads": checkpoint.get("n_heads", 8),
        "n_layers": checkpoint.get("n_layers", 4),
        "d_ff": checkpoint.get("d_ff", 1024),
        "max_seq_len": checkpoint.get("max_seq_len", 512),
    }

    model = CodeTransformer(**config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"[INFO] Model loaded from {checkpoint_path}")
    print(f"[INFO] Epoch: {checkpoint.get('epoch', '?')}, Loss: {checkpoint.get('loss', '?'):.4f}")
    print(f"[INFO] Device: {device}")

    return model, tokenizer, device


def generate_code(
    prompt,
    model,
    tokenizer,
    device,
    max_new_tokens=256,
    temperature=0.8,
    top_k=50,
):
    input_ids = tokenizer.encode(prompt, add_special=True)
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)

    output_ids = model.generate(
        input_tensor,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_id=tokenizer.eos_id,
    )

    output_ids = output_ids[0].tolist()
    generated = tokenizer.decode(output_ids, skip_special=True)
    return generated


def interactive_mode(model, tokenizer, device):
    print("\n" + "=" * 60)
    print("  Code Transformer - Interactive Mode")
    print("  Type 'quit' or 'exit' to stop")
    print("=" * 60 + "\n")

    while True:
        try:
            prompt = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[EXIT]")
            break

        if not prompt:
            continue
        if prompt.lower() in ("quit", "exit", "q"):
            print("[EXIT]")
            break

        code = generate_code(prompt, model, tokenizer, device)
        print("\n" + code + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate code with trained model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--tokenizer", type=str, default="tokenizer.json")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.checkpoint):
        print(f"[ERROR] Checkpoint not found: {args.checkpoint}")
        print("[HINT] Run train.py first to train the model.")
        exit(1)

    if not os.path.exists(args.tokenizer):
        print(f"[ERROR] Tokenizer not found: {args.tokenizer}")
        exit(1)

    model, tokenizer, device = load_model(args.checkpoint, args.tokenizer)

    if args.interactive or args.prompt is None:
        interactive_mode(model, tokenizer, device)
    else:
        code = generate_code(
            args.prompt, model, tokenizer, device,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(code)
