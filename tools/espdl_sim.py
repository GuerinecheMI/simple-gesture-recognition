"""
espdl_sim.py - run an ESP32-S3 .espdl model on the PC with integer arithmetic.

Reads the same INT8 weights and exponents the board reads, so detector and classifier can be
checked without hardware. Covers only the operators used by this project's two models.

    python tools/espdl_sim.py models/gesture_cnn.espdl     # check against the embedded test vector
"""
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F
from esp_ppq.parser.espdl.FlatBuffers.Dl.Model import Model

DTYPES = {2: np.uint8, 3: np.int8, 5: np.int16, 6: np.int32, 7: np.int64, 1: np.float32}


def _s(x):
    return x.decode() if x else ""


def _tensor(t):
    """-> (raw values in stored order, dims, exponent)"""
    dims = [t.Dims(i) for i in range(t.DimsLength())]
    n = int(np.prod(dims)) if dims else 1
    dt = DTYPES[t.DataType()]
    if t.RawDataLength():
        start = t._tab.Vector(t._tab.Offset(20))
        raw = bytes(t._tab.Bytes[start:start + t.RawDataLength() * 16])
        v = np.frombuffer(raw, dt)[:n]
    elif t.Int64DataLength():
        v = t.Int64DataAsNumpy()
    elif t.Int32DataLength():
        v = t.Int32DataAsNumpy()
    else:
        v = t.FloatDataAsNumpy()
    return np.array(v), dims, (t.Exponents(0) if t.ExponentsLength() else 0)


def _unpack_filter(v, dims, group):
    """(N/16)HWC16 packed filter -> N,C,H,W"""
    h, w = dims[:2]
    c, n = (dims[2], dims[3]) if group == 1 else (dims[3], dims[2])
    a = n // 16 * 16
    k = a * h * w * c
    out = v[:k].reshape(a // 16, h, w, c, 16).transpose(0, 4, 1, 2, 3).reshape(a, h, w, c)
    if n > a:
        rest = v[k:]
        if group == 1:
            rest = rest.reshape(n - a, h, w, c)
        else:
            rest = rest.reshape(c, h, w, n - a).transpose(3, 1, 2, 0)
        out = np.concatenate([out, rest])
    return out.transpose(0, 3, 1, 2)


def _attrs(node):
    d = {}
    for i in range(node.AttributeLength()):
        a = node.Attribute(i)
        if a.I():
            v = a.I().I()
        elif a.IntsLength():
            v = [a.Ints(k) for k in range(a.IntsLength())]
        elif a.F():
            v = a.F().F()
        else:
            v = _s(a.SAsNumpy().tobytes()) if a.SLength() else None
        d[_s(a.Name())] = v
    return d


def _requant(x, shift):
    """x * 2**shift, round half up, saturate to int8"""
    return torch.floor(x * 2.0 ** shift + 0.5).clamp(-128, 127)


class EspdlModel:
    def __init__(self, path):
        b = open(path, "rb").read()
        if b[:4] != b"EDL2":
            raise ValueError(f"{path} is not an EDL2 model")
        g = Model.GetRootAs(b[16:16 + struct.unpack("<I", b[8:12])[0]], 0).Graph()
        self.exp = {}
        for count, get in ((g.ValueInfoLength, g.ValueInfo), (g.InputLength, g.Input), (g.OutputLength, g.Output)):
            for i in range(count()):
                v = get(i)
                if v.ExponentsLength():
                    self.exp[_s(v.Name())] = v.Exponents(0)
        self.inputs = [_s(g.Input(i).Name()) for i in range(g.InputLength())]
        self.outputs = [_s(g.Output(i).Name()) for i in range(g.OutputLength())]
        init = {_s(g.Initializer(i).Name()): _tensor(g.Initializer(i)) for i in range(g.InitializerLength())}
        self.test_in = [_tensor(g.TestInputsValue(i)) for i in range(g.TestInputsValueLength())]
        self.test_out = [_tensor(g.TestOutputsValue(i)) for i in range(g.TestOutputsValueLength())]
        self.nodes = []
        for i in range(g.NodeLength()):
            n = g.Node(i)
            op, a = _s(n.OpType()), _attrs(n)
            ins = [_s(n.Input(j)) for j in range(n.InputLength())]
            outs = [_s(n.Output(j)) for j in range(n.OutputLength())]
            p = {}
            if op in ("Conv", "Gemm"):
                v, dims, e = init[ins[1]]
                bias, _, be = init[ins[2]]
                p = dict(w=torch.tensor(_unpack_filter(v, dims, a.get("group", 1)), dtype=torch.float64),
                         b=torch.tensor(bias.copy(), dtype=torch.float64), we=e, be=be)
            elif op in ("Split", "Resize"):
                p = dict(c=init[ins[-1]][0].tolist())
            self.nodes.append((op, ins, outs, a, p))

    def quantize(self, x):
        """float N,C,H,W -> int8 grid of the model input"""
        return _requant(torch.as_tensor(x, dtype=torch.float64), -self.exp[self.inputs[0]])

    @torch.no_grad()
    def run_int(self, x):
        """x: integer-valued N,C,H,W. Returns {output name: integer tensor}. 4-D tensors stay N,C,H,W."""
        t, e = {self.inputs[0]: x.double()}, dict(self.exp)
        for op, ins, outs, a, p in self.nodes:
            x, ie = t[ins[0]], e[ins[0]]
            oe = e.setdefault(outs[0], ie)
            if op in ("Conv", "Gemm"):
                acc = ie + p["we"]
                bias = p["b"] * 2.0 ** (p["be"] - acc)
                if op == "Gemm":
                    y = F.linear(x.reshape(x.shape[0], -1), p["w"][:, :, 0, 0], bias)
                else:
                    top, left, bottom, right = a["pads"] if a["pads"][0] == a["pads"][1] else (
                        a["pads"][0], a["pads"][1], a["pads"][2], a["pads"][3])
                    y = F.conv2d(F.pad(x, (left, right, top, bottom)), p["w"], bias, a["strides"], 0,
                                 a["dilations"], a["group"])
                y = _requant(y, acc - oe)
                t[outs[0]] = y.clamp(min=0) if a.get("activation") == "Relu" else y
            elif op == "Add":
                t[outs[0]] = _requant(x * 2.0 ** ie + t[ins[1]] * 2.0 ** e[ins[1]], -oe)
            elif op == "Concat":
                assert a["axis"] == 3
                t[outs[0]] = torch.cat([_requant(t[i], e[i] - oe) for i in ins], 1)
            elif op == "Split":
                assert a["axis"] == 3
                for o, part in zip(outs, torch.split(x, p["c"], 1)):
                    t[o] = _requant(part, ie - e.setdefault(o, ie))
            elif op == "MaxPool":
                t[outs[0]] = F.max_pool2d(x, a["kernel_shape"], a["strides"], a["pads"][0])
            elif op == "GlobalAveragePool":
                t[outs[0]] = _requant(x.mean((2, 3), keepdim=True), ie - oe)
            elif op == "Resize":
                sc = p["c"]                                # N,C,H,W scales
                assert a["mode"] == "nearest" and sc == [1, 1, 2, 2], sc
                t[outs[0]] = x.repeat_interleave(2, 2).repeat_interleave(2, 3)
            elif op == "RequantizeLinear":
                t[outs[0]] = _requant(x, ie - oe)
            elif op in ("Transpose", "Flatten"):           # only after global pooling (1x1), so order is unchanged
                assert x.shape[2:] == (1, 1) or x.dim() == 2 or op == "Flatten" and x.shape[2:] == (1, 1)
                t[outs[0]] = x if op == "Transpose" else x.flatten(1)
            else:
                raise NotImplementedError(op)
        return {o: t[o] for o in self.outputs}

    def run(self, x):
        """float in -> dequantised float outputs"""
        return {k: v * 2.0 ** self.exp[k] for k, v in self.run_int(self.quantize(x)).items()}

    def self_test(self):
        """Largest integer difference against the test vector esp-ppq stored in the file."""
        if not self.test_in:
            return None
        v, dims, _ = self.test_in[0]
        x = torch.tensor(v.reshape(dims).copy(), dtype=torch.float64).permute(0, 3, 1, 2)
        got = self.run_int(x)[self.outputs[0]].numpy().ravel()
        return got, self.test_out[0][0].ravel()


if __name__ == "__main__":
    r = EspdlModel(sys.argv[1]).self_test()
    if r is None:
        sys.exit("no test vector in this file")
    print("simulated:", r[0].astype(int).tolist())
    print("expected :", r[1].astype(int).tolist())
    sys.exit(0 if np.abs(r[0] - r[1]).max() <= 1 else "MISMATCH")
