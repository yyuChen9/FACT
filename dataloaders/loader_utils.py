from torch.utils.data import DataLoader
from torchvision import transforms

from .CXR_dataset import CXRDataset
from .NIH_dataset import NIHDataset
from .ODIR_dataset import ODIRDataset
from .RSNA_dataset import RSNADataset


DATASET_CONFIGS = {
    "NIH": {
        "dataset": NIHDataset,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "vertical_flip": True,
    },
    "ODIR": {
        "dataset": ODIRDataset,
        "mean": [0.4365, 0.2795, 0.1539],
        "std": [0.2889, 0.2082, 0.1458],
        "vertical_flip": True,
        "autocontrast": True,
    },
    "RSNA": {
        "dataset": RSNADataset,
        "mean": [0.456, 0.456, 0.456],
        "std": [0.224, 0.224, 0.224],
    },
    "CXR-LT": {
        "dataset": CXRDataset,
        "mean": [0.475259, 0.475259, 0.475259],
        "std": [0.301037, 0.301037, 0.301037],
        "vertical_flip": True,
    },
    "CXR-LT-clean": {
        "dataset": CXRDataset,
        "mean": [0.475259, 0.475259, 0.475259],
        "std": [0.301037, 0.301037, 0.301037],
        "vertical_flip": True,
    },
}


def _build_transforms(args, config):
    normalize = transforms.Normalize(config["mean"], config["std"])
    train_steps = [transforms.Resize(args.scale_size)]
    if config.get("autocontrast"):
        train_steps.append(transforms.RandomAutocontrast())
    train_steps.append(transforms.RandomHorizontalFlip())
    if config.get("vertical_flip"):
        train_steps.append(transforms.RandomVerticalFlip())
    train_steps.extend([
        transforms.RandomCrop(args.patch_size),
        transforms.ToTensor(),
        normalize,
    ])
    val_steps = [
        transforms.Resize(args.scale_size),
        transforms.RandomCrop(args.patch_size),
        transforms.ToTensor(),
        normalize,
    ]
    return transforms.Compose(train_steps), transforms.Compose(val_steps)


def _build_loader(dataset, args, shuffle):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        drop_last=False,
    )


def get_dataloader(args):
    try:
        config = DATASET_CONFIGS[args.data_set]
    except KeyError as error:
        raise ValueError(f"Unknown dataset: {args.data_set}") from error

    train_transform, val_transform = _build_transforms(args, config)
    dataset_class = config["dataset"]
    train_dataset = dataset_class(
        split_dir=args.metadata_dir,
        data_dir=args.dataset_dir,
        split="train",
        transform=train_transform,
    )
    val_dataset = dataset_class(
        split_dir=args.metadata_dir,
        data_dir=args.dataset_dir,
        split="val",
        transform=val_transform,
    )
    return (
        _build_loader(train_dataset, args, shuffle=True),
        _build_loader(val_dataset, args, shuffle=False),
    )
