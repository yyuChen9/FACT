from .image_dataset import SingleImageDataset


class RSNADataset(SingleImageDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, label_keys=("label", "arr_0"), **kwargs)
