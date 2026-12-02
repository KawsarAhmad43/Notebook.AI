# Phase 05: Computer Vision, Deep Transfer Learning & 3D Vision

> Master Conv2d via im2col, ResNet/ConvNeXt/ViT, Detection/Tracking/SAM, Deep Transfer Learning, Contrastive SSL, Knowledge Distillation, and 3D/NeRF/3DGS.

## Topics / Chapters

### [05.01 — Conv2d via im2col, Receptive Fields & Depthwise Convs](./01_convolutions_im2col/index.html)
- **Intuition:** Convolutions encode local translation equivariance; GPUs lower them into fast BLAS matrix multiplication via im2col.
- **Industry:** Core to edge vision, custom kernels, and ViT/VLM patch embedding layers.
- **Exercises:** 1 tasks in `./01_convolutions_im2col/exercises/`

### [05.02 — ResNets, ConvNeXt & Vision Transformers (ViT)](./02_resnet_convnext_vit/index.html)
- **Intuition:** Skip connections fixed gradient collapse in deep CNNs; ViTs replaced local convolutions with global patch attention.
- **Industry:** SigLIP, EVA-CLIP, and DINOv2 ViTs serve as the standard visual encoders in multimodal AI.
- **Exercises:** 1 tasks in `./02_resnet_convnext_vit/exercises/`

### [05.03 — Detection, Multi-Object Tracking & Segmentation (YOLO/DETR/SAM)](./03_detection_tracking_segmentation/index.html)
- **Intuition:** Localization and pixel masks require multi-scale feature pyramids, IoU/NMS post-processing or Hungarian set matching, and temporal association.
- **Industry:** Powers autonomous driving, robotics, retail checkout, medical segmentation, and document layout parsing.
- **Exercises:** 1 tasks in `./03_detection_tracking_segmentation/exercises/`

### [05.04 — Deep Transfer Learning, Contrastive SSL & Knowledge Distillation](./04_deep_transfer_ssl_distillation/index.html)
- **Intuition:** Labeling millions of images is expensive; transfer learning, self-supervised learning (SimCLR/DINO/MAE), and distillation bridge the gap.
- **Industry:** DINOv2 + linear/LoRA probes and teacher-student distillation are everyday industry patterns.
- **Exercises:** 2 tasks in `./04_deep_transfer_ssl_distillation/exercises/`

### [05.05 — 3D Vision: Point Clouds, Camera Geometry, NeRF & 3D Gaussian Splatting](./05_3d_vision_nerf_gaussian_splatting/index.html)
- **Intuition:** 2D pixels lose depth and occlusion; robotics, AR/VR, and autonomous vehicles reason in 3D coordinates and radiance fields.
- **Industry:** Used at Tesla, Waymo, Apple Vision, Meta Reality Labs, and 3D world generation startups.
- **Exercises:** 1 tasks in `./05_3d_vision_nerf_gaussian_splatting/exercises/`
