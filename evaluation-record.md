# A100 深度估计验证记录

## NYUv2 全量复现基线

下表取自 A100 全量运行汇总。每个模型使用同一清单的 654 张图。复现时核对快照、配方、输入清单和评分协议，运行批量与精度策略见对应运行摘要。

| 模型 ID | AbsRel ↓ | δ1 ↑ |
|---|---:|---:|
| Intel/dpt-large | 0.092198 | 0.914871 |
| LiheYoung/depth-anything-small-hf | 0.052235 | 0.972049 |
| prs-eth/marigold-depth-lcm-v1-0 | 0.064536 | 0.953605 |
| Intel/dpt-hybrid-midas | 0.090758 | 0.918085 |
| LiheYoung/depth-anything-large-hf | 0.043333 | 0.979535 |
| depth-anything/Depth-Anything-V2-Large-hf | 0.042803 | 0.978658 |
| depth-anything/Depth-Anything-V2-Small-hf | 0.051013 | 0.973009 |
| prs-eth/marigold-depth-v1-0 | 0.060046 | 0.957819 |
| prs-eth/marigold-depth-v1-1 | 0.059142 | 0.959077 |
| depth-anything/Depth-Anything-V2-Small | 0.050877 | 0.973120 |
| depth-anything/Depth-Anything-V2-Base | 0.045444 | 0.977077 |
| depth-anything/Depth-Anything-V2-Large | 0.042678 | 0.978746 |
| depth-anything/DA3-SMALL | 0.085896 | 0.923013 |
| depth-anything/DA3NESTED-GIANT-LARGE | 0.081388 | 0.944025 |
| depth-anything/DA3NESTED-GIANT-LARGE-1.1 | 0.079402 | 0.949028 |
| apple/DepthPro-hf | 0.091764 | 0.934813 |
| vinvino02/glpn-nyu | 0.098259 | 0.915172 |
| Intel/zoedepth-nyu-kitti | 0.132962 | 0.889958 |
| apple/DepthPro | 0.091765 | 0.934768 |
| LiheYoung/depth_anything_vitl14 | 0.043350 | 0.979603 |
| jingheya/lotus-depth-g-v1-0 | 0.054752 | 0.965314 |
| tencent/DepthCrafter | 0.081826 | 0.935131 |
