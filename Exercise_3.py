from __future__ import annotations

import argparse
import json
import string
from pathlib import Path
from typing import Any

try:
    import numpy as np
except Exception:
    np = None

try:
    from PIL import Image
except Exception:
    Image = None

try:
    import librosa
except Exception:
    librosa = None


def load_text_file(filepath: Path) -> list[str]:
    lines: list[str] = []
    with filepath.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            line = line.translate(str.maketrans("", "", string.punctuation))
            line = line.lower()
            if line:
                lines.append(line)
    return lines


def tokenize(text: str) -> list[str]:
    return text.split()


def load_images_from_folder(folder_path: Path) -> list[tuple[str, Any]]:
    if Image is None:
        raise RuntimeError("Pillow(PIL) is not installed.")
    images: list[tuple[str, Any]] = []
    exts = {".jpg", ".jpeg", ".png"}
    for p in sorted(folder_path.iterdir()):
        if p.is_file() and p.suffix.lower() in exts:
            try:
                img = Image.open(p).convert("RGB")
                images.append((p.name, img))
            except Exception as e:
                print(f"[WARN] image load failed: {p.name} ({e})")
    return images


def preprocess_image(img: Any, desired_size: tuple[int, int] = (224, 224)) -> Any:
    if np is None:
        raise RuntimeError("numpy is not installed.")
    img_resized = img.resize(desired_size)
    arr = np.array(img_resized, dtype=np.float32)
    arr /= 255.0
    return arr


def load_audio_file(file_path: Path, sr: int = 16000) -> tuple[Any, int]:
    if librosa is None:
        raise RuntimeError("librosa is not installed.")
    audio, sample_rate = librosa.load(str(file_path), sr=sr)
    return audio, sample_rate


def extract_mfcc(audio: Any, sr: int = 16000, n_mfcc: int = 13) -> Any:
    if librosa is None:
        raise RuntimeError("librosa is not installed.")
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return mfccs


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def summarize_array(x: Any) -> dict[str, Any]:
    if np is None or x is None:
        return {"available": False}
    try:
        return {"available": True, "shape": list(x.shape), "dtype": str(x.dtype)}
    except Exception:
        return {"available": True, "info": str(type(x))}


def run_pipeline(
    text_path: Path | None,
    image_dir: Path | None,
    audio_path: Path | None,
    out_dir: Path | None,
) -> int:
    summary: dict[str, Any] = {"text": {}, "images": {}, "audio": {}, "saved": {}}

    if out_dir is not None:
        ensure_dir(out_dir)

    if text_path is not None:
        try:
            text_lines = load_text_file(text_path)
            tokens = [tokenize(line) for line in text_lines]
            n_tokens = sum(len(t) for t in tokens)
            print(f"Text lines loaded: {len(text_lines)}")
            print(f"Total tokens: {n_tokens}")
            summary["text"] = {"file": str(text_path), "lines": len(text_lines), "total_tokens": n_tokens}
            if out_dir is not None:
                (out_dir / "text_cleaned.json").write_text(
                    json.dumps(text_lines, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (out_dir / "text_tokens.json").write_text(
                    json.dumps(tokens, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                summary["saved"]["text_cleaned"] = "text_cleaned.json"
                summary["saved"]["text_tokens"] = "text_tokens.json"
        except FileNotFoundError:
            print(f"[WARN] text file not found: {text_path}")
            summary["text"] = {"file": str(text_path), "error": "not_found"}
        except Exception as e:
            print(f"[WARN] text processing failed: {e}")
            summary["text"] = {"file": str(text_path), "error": str(e)}

    image_arrays = None
    if image_dir is not None:
        try:
            imgs = load_images_from_folder(image_dir)
            print(f"Images loaded: {len(imgs)}")
            if np is not None and len(imgs) > 0:
                image_arrays = np.stack([preprocess_image(img) for _, img in imgs], axis=0)
                print(f"Image batch shape: {image_arrays.shape}")
            summary["images"] = {"dir": str(image_dir), "count": len(imgs), "array": summarize_array(image_arrays)}
            if out_dir is not None and np is not None and image_arrays is not None:
                np.save(out_dir / "images.npy", image_arrays)
                summary["saved"]["images"] = "images.npy"
        except FileNotFoundError:
            print(f"[WARN] image directory not found: {image_dir}")
            summary["images"] = {"dir": str(image_dir), "error": "not_found"}
        except Exception as e:
            print(f"[WARN] image processing failed: {e}")
            summary["images"] = {"dir": str(image_dir), "error": str(e)}

    mfcc = None
    if audio_path is not None:
        try:
            audio, sr = load_audio_file(audio_path, sr=16000)
            print(f"Loaded audio samples: {len(audio)} (sr={sr})")
            mfcc = extract_mfcc(audio, sr=sr, n_mfcc=13)
            if np is not None:
                print(f"MFCC shape: {mfcc.shape}")
            summary["audio"] = {"file": str(audio_path), "sr": sr, "samples": int(len(audio)), "mfcc": summarize_array(mfcc)}
            if out_dir is not None and np is not None:
                np.save(out_dir / "mfcc.npy", mfcc)
                summary["saved"]["mfcc"] = "mfcc.npy"
        except FileNotFoundError:
            print(f"[WARN] audio file not found: {audio_path}")
            summary["audio"] = {"file": str(audio_path), "error": "not_found"}
        except Exception as e:
            print(f"[WARN] audio processing failed: {e}")
            summary["audio"] = {"file": str(audio_path), "error": str(e)}

    if out_dir is not None:
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved summary to: {out_dir / 'summary.json'}")

    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--text", type=str, default="", help="Path to a text file (e.g., dataset.txt)")
    p.add_argument("--images", type=str, default="", help="Path to an image folder (jpg/png)")
    p.add_argument("--audio", type=str, default="", help="Path to an audio file (wav/mp3/etc.)")
    p.add_argument("--out", type=str, default="processed", help="Output folder for processed artifacts (optional)")
    p.add_argument("--no-out", action="store_true", help="Do not write outputs (prints only)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    text_path = Path(args.text) if args.text else None
    image_dir = Path(args.images) if args.images else None
    audio_path = Path(args.audio) if args.audio else None
    out_dir = None if args.no_out else Path(args.out)

    if text_path is None and image_dir is None and audio_path is None:
        print("No input provided. Example:")
        print("  python exercise3.py --text dataset.txt --images images/ --audio example.wav")
        return

    run_pipeline(text_path, image_dir, audio_path, out_dir)


if __name__ == "__main__":
    main()