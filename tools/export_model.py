#!/usr/bin/env python3
"""
Ekspor best.pt (Ultralytics YOLO) ke ONNX untuk aplikasi web ini.

Pemakaian (di Colab atau komputer dengan ultralytics terpasang):
    python tools/export_model.py --weights /path/ke/best.pt --imgsz 640

Hasil:
    models/best.onnx      model untuk browser
    models/classes.json   nama kelas sesuai urutan di model (dari model.names)

Catatan:
  - Pakai imgsz yang sama dengan saat training (640 di skrip Anda).
  - Biarkan FP32 (half=False). Browser/WASM tidak andal untuk FP16.
  - nms=False (bawaan) didukung penuh. Aplikasi melakukan NMS sendiri.
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "models"))
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    channels = None
    try:
        channels = int(model.model.yaml.get("channels", 3))
    except Exception:
        pass
    if channels not in (None, 3):
        print(
            f"\nPERINGATAN: model ini menerima {channels} kanal input (bukan 3 kanal RGB).\n"
            "Aplikasi web ini hanya mendukung model RGB 3 kanal (mis. EXP_01_RGB). "
            "ONNX tetap diekspor, tetapi aplikasi akan menolaknya.\n"
        )
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
        dynamic=False,
        half=False,
        nms=False,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "best.onnx"
    shutil.copy2(exported, dst)

    names = model.names
    classes = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    (out_dir / "classes.json").write_text(json.dumps(classes, ensure_ascii=False), encoding="utf-8")

    print(f"\nModel   : {dst} ({dst.stat().st_size / 1048576:.1f} MB)")
    print(f"Kelas   : {classes}")
    print("Selesai. Salin folder aplikasi ke hosting HTTPS, atau pilih best.onnx langsung di aplikasi.")


if __name__ == "__main__":
    main()
