import torch
from model import CodeTransformer
from tokenizer import CharTokenizer


def load_model(checkpoint_path, tokenizer_path, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = CharTokenizer.load(tokenizer_path)

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})

    model = CodeTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=config.get("d_model", 256),
        n_heads=config.get("n_heads", 8),
        n_layers=config.get("n_layers", 4),
        d_ff=config.get("d_ff", 1024),
        max_len=config.get("seq_len", 512),
        dropout=0.0,
    ).to(device)

    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(f"Model loaded from {checkpoint_path}")
    print(f"  Step: {checkpoint.get('step', 'N/A')}")
    print(f"  Val Loss: {checkpoint.get('val_loss', 'N/A')}")

    return model, tokenizer, device


def generate_code(
    prompt,
    model,
    tokenizer,
    device,
    max_new_tokens=500,
    temperature=0.8,
    top_k=50,
):
    tokens = tokenizer.encode(prompt)
    idx = torch.tensor([tokens], dtype=torch.long, device=device)

    output = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )

    generated = tokenizer.decode(output[0].tolist())
    return generated


def interactive_mode(model, tokenizer, device):
    print("\n" + "=" * 60)
    print("Code Generation Neural Network - Interactive Mode")
    print("=" * 60)
    print("Commands:")
    print("  :temp <value>  - Set temperature (0.1 - 2.0)")
    print("  :topk <value>  - Set top-k (1 - 100)")
    print("  :len <value>   - Set max generation length")
    print("  :quit          - Exit")
    print("=" * 60 + "\n")

    temperature = 0.8
    top_k = 50
    max_len = 500

    while True:
        try:
            prompt = input("Prompt > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not prompt:
            continue

        if prompt == ":quit":
            print("Goodbye!")
            break

        if prompt.startswith(":temp"):
            try:
                temperature = float(prompt.split()[1])
                print(f"Temperature set to {temperature}")
            except (IndexError, ValueError):
                print("Usage: :temp <value>")
            continue

        if prompt.startswith(":topk"):
            try:
                top_k = int(prompt.split()[1])
                print(f"Top-k set to {top_k}")
            except (IndexError, ValueError):
                print("Usage: :topk <value>")
            continue

        if prompt.startswith(":len"):
            try:
                max_len = int(prompt.split()[1])
                print(f"Max length set to {max_len}")
            except (IndexError, ValueError):
                print("Usage: :len <value>")
            continue

        print("\n--- Generated Code ---")
        generated = generate_code(
            prompt, model, tokenizer, device,
            max_new_tokens=max_len,
            temperature=temperature,
            top_k=top_k,
        )
        print(generated)
        print("--- End ---\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate code with trained model")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--tokenizer", type=str, default="checkpoints/tokenizer.json")
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--max_tokens", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--interactive", action="store_true")

    args = parser.parse_args()

    model, tokenizer, device = load_model(args.checkpoint, args.tokenizer)

    if args.interactive or args.prompt is None:
        interactive_mode(model, tokenizer, device)
    else:
        output = generate_code(
            args.prompt, model, tokenizer, device,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print(output)
