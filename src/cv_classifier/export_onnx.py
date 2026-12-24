"""Export VisionGuard PyTorch model to ONNX FP32 + INT8 and benchmark CPU latency."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from cv_classifier.dataset import DEFECT_CLASSES
from cv_classifier.model import VisionGuardNet


def _benchmark_fn(fn: Any, runs: int = 30) -> float:
    for _ in range(3):
        fn()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    return round(((time.perf_counter() - t0) / runs) * 1000.0, 2)


def export_and_benchmark(artifact_dir: Path | str = Path("artifacts")) -> dict[str, Any]:
    """Export checkpoint to ONNX FP32 & INT8, check parity, and benchmark CPU ms."""
    out_dir = Path(artifact_dir)
    ckpt = torch.load(out_dir / "visionguard.pt", map_location="cpu", weights_only=True)
    image_size = int(ckpt["image_size"])
    classes = list(ckpt.get("classes", DEFECT_CLASSES))

    net = VisionGuardNet(num_classes=len(classes), pretrained=False, freeze_backbone=False)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    dummy = torch.randn(1, 3, image_size, image_size)
    onnx_fp32_path = out_dir / "visionguard.onnx"
    onnx_int8_path = out_dir / "visionguard_int8.onnx"

    torch.onnx.export(
        net,
        dummy,
        str(onnx_fp32_path),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QUInt8,
    )

    with torch.no_grad():
        pt_logits = net(dummy).numpy()

    fp32_sess = ort.InferenceSession(str(onnx_fp32_path), providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(onnx_int8_path), providers=["CPUExecutionProvider"])

    np_inp = dummy.numpy()
    fp32_logits = fp32_sess.run(None, {"image": np_inp})[0]
    int8_logits = int8_sess.run(None, {"image": np_inp})[0]

    max_diff = float(np.max(np.abs(pt_logits - fp32_logits)))
    int8_argmax_match = bool(np.argmax(pt_logits) == np.argmax(int8_logits))

    pt_ms = _benchmark_fn(lambda: net(dummy))
    fp32_ms = _benchmark_fn(lambda: fp32_sess.run(None, {"image": np_inp}))
    int8_ms = _benchmark_fn(lambda: int8_sess.run(None, {"image": np_inp}))

    report = {
        "fp32_max_abs_diff": round(max_diff, 6),
        "int8_top1_parity": int8_argmax_match,
        "pytorch_fp32_ms": pt_ms,
        "onnx_fp32_ms": fp32_ms,
        "onnx_int8_ms": int8_ms,
        "fp32_size_kb": round(onnx_fp32_path.stat().st_size / 1024.0, 1),
        "int8_size_kb": round(onnx_int8_path.stat().st_size / 1024.0, 1),
    }

    meta_path = out_dir / "metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["onnx_benchmark"] = report
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = export_and_benchmark()
    print("=== VisionGuard ONNX Export & CPU Benchmark ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
