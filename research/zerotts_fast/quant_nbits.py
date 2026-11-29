"""Nén CHỈ TRỌNG SỐ MatMul (MatMulNBits, 8-bit block 32), tính toán vẫn fp32 (accuracy_level 1) -> giữ chất lượng, giảm băng thông bộ nhớ.
  .venv-zerotts\Scripts\python research\zerotts_fast\quant_nbits.py <vào.onnx> <ra.onnx> [bits=8] [acc=1]
"""
import sys, os, onnx
from onnxruntime.quantization import matmul_nbits_quantizer as mq
src, dst = sys.argv[1], sys.argv[2]
bits = int(sys.argv[3]) if len(sys.argv) > 3 else 8; acc = int(sys.argv[4]) if len(sys.argv) > 4 else 1
m = onnx.load(src); g = m.graph
init = {t.name for t in g.initializer}
alias = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity" and n.input[0] in init}
for n in g.node:
    for i, x in enumerate(n.input):
        if x in alias: n.input[i] = alias[x]
keep = [n for n in g.node if not (n.op_type == "Identity" and n.output[0] in alias)]
del g.node[:]; g.node.extend(keep)
cfg = mq.DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=acc, bits=bits)
q = mq.MatMulNBitsQuantizer(m, bits=bits, block_size=32, is_symmetric=True, accuracy_level=acc, algo_config=cfg)
q.process()
q.model.save_model_to_file(dst, use_external_data_format=False)
print(f"{os.path.basename(dst)}: {os.path.getsize(dst)/1e6:.0f} MB")
