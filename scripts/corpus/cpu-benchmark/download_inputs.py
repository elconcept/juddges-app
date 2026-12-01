"""Download only immutable public benchmark inputs and verify large file SHA256."""
import concurrent.futures
import argparse
import hashlib
import json
import pathlib
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
MODEL = "intfloat/multilingual-e5-base"
REV = "d128750597153bb5987e10b1c3493a34e5a4502a"
DATA_REV = "440826ddcca8e6a8d8999bd4c7711a6f98d270fc"


def get(url, path, expected=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and expected:
        h = hashlib.sha256()
        with path.open("rb") as cached:
            while block := cached.read(1024 * 1024):
                h.update(block)
        if h.hexdigest() == expected:
            return {"url": url, "local_path": str(path), "bytes": path.stat().st_size,
                    "sha256": expected, "download_seconds": 0, "cache_hit": True}
    began = time.perf_counter()
    digest = hashlib.sha256()
    size = 0
    temp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=90) as response, temp.open("wb") as out:
        while data := response.read(1024 * 1024):
            digest.update(data)
            size += len(data)
            out.write(data)
    sha = digest.hexdigest()
    if expected and sha != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}: {sha}")
    temp.replace(path)
    result = {"url": url, "local_path": str(path), "bytes": size,
              "sha256": sha, "download_seconds": time.perf_counter() - began}
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-fp32", action="store_true", help="Download the 1.11GB reference graph for quantization comparison")
    args = parser.parse_args()
    files = {
        "onnx/model_qint8_avx512_vnni.onnx": "2523551878658b305550d8759443822dbfda9ed9c8012ef2c354ba2c5b9de503",
        "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626",
        "tokenizer_config.json": "efb5c0d09722e5fe59a462cd2a9976ee216d55b037597d997cd3fe833216da15",
        "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
        "config.json": "9dab198f24c8c0879e481cf7822005d5ecbceedbacb390ffafa594e28d31bac4",
        "1_Pooling/config.json": "f586ab6c734af7b8d14d898bfa7faa886f23b46f86dd1730514309893af13d75",
        "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
        "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    }
    if args.include_fp32:
        files["onnx/model.onnx"] = "84a4d426f7e87a6bf5bf195f0bae2c4a7d15f675b23ca96f42fab8326d7a77aa"
    tasks = []
    for name, checksum in files.items():
        tasks.append((f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}",
                      ROOT / "model" / name, checksum))
    tasks.append((f"https://huggingface.co/datasets/JuDDGES/juddges-pl/resolve/{DATA_REV}/data/nsa-00045.parquet",
                  ROOT / "nsa-00045.parquet", "ef5a951440841b026d5cd184c0e58bb55e1eabd4868594f04fc32172096cf10d"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        receipts = list(executor.map(lambda t: get(*t), tasks))
    (ROOT / "download-receipts.json").write_text(json.dumps(receipts, indent=2) + "\n")
