"""TileOPs #31 public tensor contracts, selected by manifest name."""

import torch
import torch.nn.functional as F

from tileops.kernels.quantization import GroupKernel
from tileops.ops import Op

NAMES = (
    "INT8QuantPerTensorFwdOp",
    "INT8QuantPerChannelFwdOp",
    "INT8QuantPerBlockFwdOp",
    "INT8DequantPerTensorFwdOp",
    "INT8DequantPerChannelFwdOp",
    "INT8DequantPerBlockFwdOp",
    "SmoothQuantFwdOp",
    "INT4QuantPerGroupFwdOp",
    "FP8QuantPerBlockFwdOp",
    "FP8QuantFwdOp",
)


class QuantizationOp(Op):
    @property
    def default_kernel_map(self):
        return {"group": GroupKernel}

    def __init__(self, name, *, group_size=128, out_dtype=torch.float16):
        if name not in NAMES:
            raise ValueError(name)
        if name.startswith("INT4") and (group_size <= 0 or group_size % 2):
            raise ValueError("INT4 requires a positive even group_size")
        if out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError("invalid dequantization dtype")
        self.name, self.group_size, self.out_dtype = name, group_size, out_dtype
        self.dispatch_kernel()
        self.group = self.kernel_map["group"]()

    def forward(self, x, aux=None):
        name = self.name
        token = name == "FP8QuantFwdOp"
        decode = "Dequant" in name
        smooth = name == "SmoothQuantFwdOp"
        if x.ndim != (4 if token else 2) or x.shape[-1] == 0:
            raise ValueError("expected a matrix or a rank-four token tensor with positive width")
        if decode and x.dtype != torch.int8:
            raise ValueError("expected INT8 codes")
        if not decode and x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("expected floating-point input")
        if (decode or smooth) != (aux is not None):
            raise ValueError("only dequantization and SmoothQuant require a second tensor")
        if aux is not None and (aux.device != x.device or aux.dtype != torch.float32):
            raise ValueError("expected FP32 parameters on the input device")
        k = x.size(-1)
        if token:
            codes, scale = self.group(x.float().reshape(-1, k), "token")
            return scale.reshape(x.shape[:-1]), codes.reshape(x.shape).to(torch.float8_e4m3fn)
        m = x.size(0)
        blocks = (k + 127) // 128
        if name.startswith("INT4"):
            if k % self.group_size:
                raise ValueError("group_size must divide K")
            q, params = self.group(x.float().reshape(-1, self.group_size), "int4")
            return q.reshape(m, k // 2), params
        if name.startswith("FP8"):
            height = (m + 127) // 128
            padded = F.pad(x.float(), (0, -k % 128, 0, -m % 128))
            tiles = padded.view(height, 128, blocks, 128).transpose(1, 2)
            q, scale = self.group(tiles.reshape(-1, 128 * 128), "fp8")
            y = q.view(height, blocks, 128, 128).transpose(1, 2).reshape(height * 128, blocks * 128)
            return y[:m, :k].contiguous().to(torch.float8_e4m3fn), scale.view(height, blocks)

        data = x if decode else x.float()
        if smooth:
            if aux.shape != (k,):
                raise ValueError("expected one smoothing factor per column")
            data = data / aux
        if "PerTensor" in name:
            groups, shape = data.reshape(1, -1), (1,)
        elif "PerBlock" in name:
            groups, shape = F.pad(data, (0, -k % 128)).reshape(-1, 128), (m, blocks)
        else:
            groups, shape = data, (m,)
        if decode and aux.shape != shape:
            raise ValueError(f"expected scale shape {shape}")
        if not m:
            if decode:
                return x.to(self.out_dtype)
            if shape == (1,):
                raise ValueError("empty tensor has no maximum")
            return x.to(torch.int8), data.new_empty(shape)
        if decode:
            y = self.group(groups, "decode", aux)
            return y.reshape(m, -1)[:, :k].contiguous().to(self.out_dtype)
        q, scale = self.group(groups, "int8")
        return q.reshape(m, -1)[:, :k].contiguous(), scale.view(shape)
