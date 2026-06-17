import platform

import torch


def main() -> None:
    mps_available = torch.backends.mps.is_available()
    device = "mps" if mps_available else "cpu"
    sample = torch.randn(2, 3, device=device)

    print(f"Python: {platform.python_version()}")
    print(f"Torch: {torch.__version__}")
    print(f"MPS built: {torch.backends.mps.is_built()}")
    print(f"MPS available: {mps_available}")
    print(f"Using device: {device}")
    print(f"Sample shape: {tuple(sample.shape)}")
    print(f"Sample mean: {sample.float().mean().cpu().item():.4f}")


if __name__ == "__main__":
    main()
