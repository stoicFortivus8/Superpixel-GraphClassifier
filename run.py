import argparse, yaml
from src.utils import set_seed
from src.train import train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = ap.parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed", 42))
    train(cfg)

if __name__ == "__main__":
    main()
