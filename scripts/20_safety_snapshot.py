import hashlib
import importlib.metadata
import json
import os


HASH_TARGETS = [
    "predictions.csv",
    "outputs/test_proba.npy",
    "outputs/test_labels.npy",
]

PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "joblib",
    "lightgbm",
    "xgboost",
    "catboost",
    "matplotlib",
    "seaborn",
]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    missing = [p for p in HASH_TARGETS if not os.path.exists(p)]
    if missing:
        print("Missing target files for hashing:", missing)
        raise SystemExit(1)

    hashes = {}
    print("SHA256 hashes:")
    for path in HASH_TARGETS:
        digest = sha256_file(path)
        hashes[path] = digest
        print(f"  {path}: {digest}")

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/baseline_hashes.json", "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=2)
    print("\nSaved hashes to outputs/baseline_hashes.json")

    print("\nInstalled package versions (importlib.metadata):")
    for pkg in PACKAGES:
        try:
            ver = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            ver = "NOT INSTALLED"
        print(f"  {pkg}: {ver}")


if __name__ == "__main__":
    main()
