import numpy as np
import torch
import torchvision.models as models
import torch.nn as nn


def get_medical_prior(args):
    text_path = args.metadata_dir / f"{args.data_set}_Text_norm.npz"
    correlation_path = args.metadata_dir / "correlation_matrix.csv"
    missing = [path for path in (text_path, correlation_path) if not path.is_file()]
    if missing:
        missing_paths = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            "Missing dataset metadata:\n"
            f"{missing_paths}\n"
            "Generate these files with the preprocessing workflow or set "
            "--metadata-root to the correct directory."
        )

    with np.load(text_path) as data:
        text_token = torch.as_tensor(data["data"], dtype=torch.float32)

    correlation = np.genfromtxt(
        correlation_path, delimiter=",", skip_header=1, usecols=range(1, args.num_classes + 1)
    )
    correlation_matrix = torch.as_tensor(correlation > 0.1, dtype=torch.float32)

    return text_token, correlation_matrix


def _build_resnet50(output_stride):
    dilation_by_stride = {
        16: [False, False, True],
        8: [False, True, True],
    }
    try:
        dilation = dilation_by_stride[output_stride]
    except KeyError as error:
        raise ValueError(f"Unsupported ResNet output stride: {output_stride}") from error

    model = models.resnet50(
        pretrained=True,
        replace_stride_with_dilation=dilation,
    )
    return nn.Sequential(*list(model.children())[:-2]), 2048


def define_backbone(args):
    if args.backbone == 'densenet121':
        backbone = models.densenet121(pretrained=True)
        backbone = nn.Sequential(*list(backbone.children())[:-1])
        backbone_dim = 1024
    elif args.backbone == 'densenet121_16':
        densenet = models.densenet121(pretrained=True)
        densenet.features.transition1.pool = nn.Identity()
        backbone = densenet.features
        backbone_dim = 1024
    elif args.backbone == 'densenet161':
        backbone = models.densenet161(pretrained=True)
        backbone = nn.Sequential(*list(backbone.children())[:-1])
        backbone_dim = 2208
    elif args.backbone == 'resnet50':
        backbone = models.resnet50(pretrained=True)
        backbone = nn.Sequential(*list(backbone.children())[:-2])
        backbone_dim = 2048
    elif args.backbone == 'resnet50_16':
        backbone, backbone_dim = _build_resnet50(output_stride=16)
    elif args.backbone == 'resnet50_8':
        backbone, backbone_dim = _build_resnet50(output_stride=8)
    elif args.backbone == 'resnet101':
        backbone = models.resnet101(pretrained=True)
        backbone = nn.Sequential(*list(backbone.children())[:-2])
        backbone_dim = 2048
    else:
        raise ValueError(f"Unknown backbone: {args.backbone}")
    return backbone, backbone_dim
