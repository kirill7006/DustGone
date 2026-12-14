#!/usr/bin/env python3
"""
Dry-run Core ML FP16 conversion, ANE ComputePlan %, model size (MB), and per-tile
latency for DustGone v0.6.0 candidate segmentation architectures BEFORE full training.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import coremltools as ct
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ConvNeXt_Base_Weights,
    ConvNeXt_Small_Weights,
    ResNet50_Weights,
    ResNeXt50_32X4D_Weights,
    convnext_base,
    convnext_small,
    resnet50,
    resnext50_32x4d,
)


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(x + out)


class ASPPANE(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.b0 = nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))
        self.b1 = nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=2, dilation=2, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))
        self.b2 = nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=4, dilation=4, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(out_c * 3, out_c, 1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([self.b0(x), self.b1(x), self.b2(x)], dim=1))


class DecoderStage(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            ResBlock(out_c),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.proj(torch.cat([up, skip], dim=1))


def _expand_stem_conv_3to6(old_conv: nn.Conv2d) -> nn.Conv2d:
    new_conv = nn.Conv2d(
        6,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    with torch.no_grad():
        ow = old_conv.weight.data
        new_conv.weight.data[:, :3].copy_(ow)
        wl = 0.2126 * ow[:, 0:1] + 0.7152 * ow[:, 1:2] + 0.0722 * ow[:, 2:3]
        new_conv.weight.data[:, 3:4].copy_(0.45 * wl)
        new_conv.weight.data[:, 4:5].copy_(0.45 * wl)
        new_conv.weight.data[:, 5:6].copy_(0.35 * wl)
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.data.copy_(old_conv.bias.data)
    return new_conv


def _expand_conv1_3to6(old_conv1: nn.Conv2d) -> nn.Conv2d:
    return _expand_stem_conv_3to6(old_conv1)


class DustSegConvNeXtUNet(nn.Module):
    """Tier 2b ANE Backbone: Pretrained ConvNeXt-Small/Base (7x7 depthwise) + High-Res 512/256 Detail Stem."""
    def __init__(self, variant: str = "convnext_small", pretrained: bool = False):
        super().__init__()
        if variant == "convnext_base":
            bb = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT if pretrained else None)
            dims = [128, 256, 512, 1024]
        else:
            bb = convnext_small(weights=ConvNeXt_Small_Weights.DEFAULT if pretrained else None)
            dims = [96, 192, 384, 768]

        bb.features[0][0] = _expand_stem_conv_3to6(bb.features[0][0])
        self.stage1 = nn.Sequential(bb.features[0], bb.features[1])  # 128x128
        self.stage2 = nn.Sequential(bb.features[2], bb.features[3])  # 64x64
        self.stage3 = nn.Sequential(bb.features[4], bb.features[5])  # 32x32
        self.stage4 = nn.Sequential(bb.features[6], bb.features[7])  # 16x16

        self.aspp = ASPPANE(dims[3], 256)
        self.dec3 = DecoderStage(256 + dims[2], 192)    # -> 32
        self.dec2 = DecoderStage(192 + dims[1], 128)    # -> 64
        self.dec1 = DecoderStage(128 + dims[0], 64)     # -> 128

        # High-resolution detail stems at 512x512 and 256x256 so 1px specks/hairs survive stride-4 patchify
        self.det512 = nn.Sequential(
            nn.Conv2d(6, 36, 3, padding=1, bias=False),
            nn.BatchNorm2d(36),
            nn.ReLU(inplace=True),
            ResBlock(36),
        )
        self.det256 = nn.Sequential(
            nn.Conv2d(36, 48, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            ResBlock(48),
        )
        self.dec256 = DecoderStage(64 + 48, 48)         # 128 -> 256
        self.dec512 = DecoderStage(48 + 36, 36)         # 256 -> 512
        self.head = nn.Sequential(ResBlock(36), nn.Conv2d(36, 4, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d512 = self.det512(x)
        d256 = self.det256(d512)
        s1 = self.stage1(x)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.aspp(self.stage4(s3))
        u3 = self.dec3(s4, s3)
        u2 = self.dec2(u3, s2)
        u1 = self.dec1(u2, s1)
        u256 = self.dec256(u1, d256)
        u512 = self.dec512(u256, d512)
        return torch.sigmoid(self.head(u512))


class DustSegResNet50ASPP(nn.Module):
    """Tier 2 ANE Backbone: Pretrained ResNet50 (or ResNeXt50) + ASPP + 512x512 Detail Stem."""
    def __init__(self, variant: str = "resnet50", pretrained: bool = False):
        super().__init__()
        if variant == "resnext50":
            bb = resnext50_32x4d(weights=ResNeXt50_32X4D_Weights.DEFAULT if pretrained else None)
        else:
            bb = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.enc_conv1 = _expand_conv1_3to6(bb.conv1)
        self.enc_bn1 = bb.bn1
        self.enc_relu = bb.relu
        self.enc_maxpool = bb.maxpool
        self.layer1 = bb.layer1  # 256, 128x128
        self.layer2 = bb.layer2  # 512, 64x64
        self.layer3 = bb.layer3  # 1024, 32x32
        self.layer4 = bb.layer4  # 2048, 16x16

        self.aspp = ASPPANE(2048, 384)
        self.dec4 = DecoderStage(384 + 1024, 256)
        self.dec3 = DecoderStage(256 + 512, 128)
        self.dec2 = DecoderStage(128 + 256, 64)
        self.dec1 = DecoderStage(64 + 64, 48)

        self.detail_stem = nn.Sequential(
            nn.Conv2d(6, 40, 3, padding=1, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
            ResBlock(40),
            nn.Conv2d(40, 40, 3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(40),
            nn.ReLU(inplace=True),
        )
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(48, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(ResBlock(64), nn.Conv2d(64, 4, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        det = self.detail_stem(x)
        e1 = self.enc_relu(self.enc_bn1(self.enc_conv1(x)))
        e2 = self.layer1(self.enc_maxpool(e1))
        e3 = self.layer2(e2)
        e4 = self.layer3(e3)
        e5 = self.aspp(self.layer4(e4))
        d4 = self.dec4(e5, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        u1 = self.up1(d1)
        return torch.sigmoid(self.head(torch.cat([u1, det], dim=1)))


class DustSegDINOv2Hybrid(nn.Module):
    """
    Tier 3 Hybrid Foundation Model:
      Frozen DINOv2-Small/Base semantic encoder (on `sem_size` e.g. 518x518 or 336x336)
      fused with a sharp multi-scale 6-ch Detail CNN & UNet Decoder.
    """
    def __init__(
        self,
        dino_name: str = "vit_small_patch14_dinov2.lvd142m",
        sem_size: int = 518,
        pretrained: bool = False,
    ):
        super().__init__()
        self.sem_size = sem_size
        self.grid = sem_size // 14
        self.dino = timm.create_model(
            dino_name,
            pretrained=pretrained,
            num_classes=0,
            dynamic_img_size=(sem_size != 518),
        )
        for p in self.dino.parameters():
            p.requires_grad = False
        self.num_prefix = int(getattr(self.dino, "num_prefix_tokens", 1))
        dino_dim = self.dino.embed_dim
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Trainable lightweight multi-scale CNN encoder (sharp pixel cues)
        self.cnn1 = nn.Sequential(nn.Conv2d(6, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True), ResBlock(32))  # 512
        self.cnn2 = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), ResBlock(64))  # 256
        self.cnn3 = nn.Sequential(nn.Conv2d(64, 96, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(96), nn.ReLU(inplace=True), ResBlock(96))  # 128
        self.cnn4 = nn.Sequential(nn.Conv2d(96, 160, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(160), nn.ReLU(inplace=True), ResBlock(160))  # 64
        self.cnn5 = nn.Sequential(nn.Conv2d(160, 224, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(224), nn.ReLU(inplace=True), ResBlock(224))  # 32

        self.dino_proj32 = nn.Sequential(nn.Conv2d(dino_dim, 160, 1, bias=False), nn.BatchNorm2d(160), nn.ReLU(inplace=True))
        self.dec4 = DecoderStage(224 + 160 + 160, 160)  # -> 64
        self.dec3 = DecoderStage(160 + 96, 96)          # -> 128
        self.dec2 = DecoderStage(96 + 64, 64)           # -> 256
        self.dec1 = DecoderStage(64 + 32, 48)           # -> 512
        self.head = nn.Sequential(ResBlock(48), nn.Conv2d(48, 4, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = F.interpolate(x[:, :3], size=(self.sem_size, self.sem_size), mode="bilinear", align_corners=False)
        rgb = (rgb - self.mean) / self.std
        feats = self.dino.forward_features(rgb)
        patch_toks = feats[:, self.num_prefix:, :].transpose(1, 2).reshape(x.shape[0], -1, self.grid, self.grid)
        sem32 = F.interpolate(patch_toks, size=(32, 32), mode="bilinear", align_corners=False)
        sem32 = self.dino_proj32(sem32)

        c1 = self.cnn1(x)
        c2 = self.cnn2(c1)
        c3 = self.cnn3(c2)
        c4 = self.cnn4(c3)
        c5 = self.cnn5(c4)

        d4 = self.dec4(torch.cat([c5, sem32], dim=1), c4)
        d3 = self.dec3(d4, c3)
        d2 = self.dec2(d3, c2)
        d1 = self.dec1(d2, c1)
        return torch.sigmoid(self.head(d1))


def inspect_coreml(name: str, model: nn.Module) -> dict[str, Any]:
    model.eval()
    ex = torch.randn(1, 6, 512, 512)
    with torch.no_grad():
        tr = torch.jit.trace(model, ex)
    ml = ct.convert(
        tr,
        inputs=[ct.TensorType(name="input", shape=(1, 6, 512, 512), dtype=np.float16)],
        outputs=[ct.TensorType(name="probabilities", dtype=np.float16)],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
    )
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / f"{name}.mlpackage"
        ml.save(str(pkg))
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(pkg), td], check=True)
        mc = Path(td) / f"{name}.mlmodelc"
        size_mb = sum(p.stat().st_size for p in mc.rglob("*") if p.is_file()) / (1024 * 1024)

        swift_src = '''
import Foundation
import CoreML
@main struct Inspect {
  static func benchSync(_ m: MLModel, _ prov: MLDictionaryFeatureProvider) throws -> Double {
    let opts = MLPredictionOptions()
    _ = try m.prediction(from: prov, options: opts)
    var ts: [Double] = []
    for _ in 0..<5 {
      let t0 = CFAbsoluteTimeGetCurrent()
      _ = try m.prediction(from: prov, options: opts)
      ts.append((CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
    }
    return ts.reduce(0, +) / Double(ts.count)
  }
  static func main() async throws {
    let url = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
    let cfg = MLModelConfiguration(); cfg.computeUnits = .all
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: cfg)
    var comp = 0, ane = 0, gpu = 0, cpu = 0
    if case .program(let p) = plan.modelStructure, let fn = p.functions["main"] {
      for op in fn.block.operations {
        if let u = plan.deviceUsage(for: op) {
          comp += 1
          let s = String(describing: u.preferred)
          if s.contains("NeuralEngine") { ane += 1 }
          else if s.contains("GPU") { gpu += 1 }
          else { cpu += 1 }
        }
      }
    }
    let m = try MLModel(contentsOf: url, configuration: cfg)
    let arr = try MLMultiArray(shape: [1, 6, 512, 512], dataType: .float16)
    let prov = try MLDictionaryFeatureProvider(dictionary: ["input": MLFeatureValue(multiArray: arr)])
    let meanMs = try benchSync(m, prov)
    let pct = Double(ane) * 100.0 / Double(max(1, comp))
    print("{\\"anePct\\": \\(String(format: "%.1f", pct)), \\"ane\\": \\(ane), \\"gpu\\": \\(gpu), \\"cpu\\": \\(cpu), \\"msPerTile\\": \\(String(format: "%.2f", meanMs))}")
  }
}'''
        sw = Path(td) / "inspect.swift"
        sb = Path(td) / "inspect_bin"
        sw.write_text(swift_src)
        subprocess.run(["swiftc", "-parse-as-library", str(sw), "-o", str(sb)], check=True)
        out = subprocess.run([str(sb), str(mc)], check=True, capture_output=True, text=True).stdout.strip()
        info = json.loads([l for l in out.splitlines() if l.startswith("{")][-1])
        info["sizeMB"] = round(size_mb, 1)
        info["name"] = name
        return info


def main():
    import gc
    cands = [
        ("ResNet50_ASPP", lambda: DustSegResNet50ASPP("resnet50", pretrained=False)),
        ("ConvNeXt_Small_UNet", lambda: DustSegConvNeXtUNet("convnext_small", pretrained=False)),
        ("ConvNeXt_Base_UNet", lambda: DustSegConvNeXtUNet("convnext_base", pretrained=False)),
        ("DINOv2_Small_518", lambda: DustSegDINOv2Hybrid("vit_small_patch14_dinov2.lvd142m", sem_size=518, pretrained=False)),
        ("DINOv2_Small_336", lambda: DustSegDINOv2Hybrid("vit_small_patch14_dinov2.lvd142m", sem_size=336, pretrained=False)),
        ("DINOv2_Base_336", lambda: DustSegDINOv2Hybrid("vit_base_patch14_dinov2.lvd142m", sem_size=336, pretrained=False)),
    ]
    for name, ctor in cands:
        try:
            mod = ctor()
            res = inspect_coreml(name, mod)
            del mod
            gc.collect()
            print("RESULT:", json.dumps(res), flush=True)
        except Exception as e:
            print(f"FAILED {name}: {e}", flush=True)
            print("RESULT:", json.dumps(res), flush=True)
        except Exception as e:
            print(f"FAILED {name}: {e}", flush=True)


if __name__ == "__main__":
    main()
