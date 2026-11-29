"""Lượng tử hoá int8 (dynamic, chỉ trọng số MatMul) cho ONNX của ZeroTTS.
Đồ thị local_frame_decode dùng chung trọng số qua nút Identity -> bỏ Identity trỏ vào initializer trước khi quantize.
  .venv-zerotts\Scripts\python research\zerotts_fast\quant_zt.py <vào.onnx> <ra.onnx> [768x1024 ...]
"""
import sys, os, onnx
from onnxruntime.quantization import quantize_dynamic, QuantType
src, dst = sys.argv[1], sys.argv[2]
SKIP = [tuple(int(v) for v in a.split("x")) for a in sys.argv[3:]]   # vd 768x1024 = giữ fp32 các MatMul có trọng số shape này
m = onnx.load(src); g = m.graph
init = {t.name for t in g.initializer}
alias = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity" and n.input[0] in init}
for n in g.node:
    for i, x in enumerate(n.input):
        if x in alias: n.input[i] = alias[x]
for o in g.output:
    assert o.name not in alias
keep = [n for n in g.node if not (n.op_type == "Identity" and n.output[0] in alias)]
del g.node[:]; g.node.extend(keep)
dims = {t.name: tuple(t.dims) for t in g.initializer}
excl = [n.name for n in g.node if n.op_type == "MatMul" and dims.get(n.input[1]) in SKIP]
tmp = dst + ".tmp.onnx"; onnx.save(m, tmp, save_as_external_data=os.path.getsize(src) > 1.9e9)
quantize_dynamic(tmp, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], per_channel=True, nodes_to_exclude=excl)
os.remove(tmp); print(f"giữ fp32 {len(excl)} MatMul, bỏ {len(alias)} Identity -> {os.path.getsize(dst)/1e6:.0f} MB")
