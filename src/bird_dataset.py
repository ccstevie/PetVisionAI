from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class BirdDataset(Dataset):

    def __init__(
        self,
        dataframe: pd.DataFrame,
        data_dir: str = "data",
        transform=None,
    ):
        self.dataframe = dataframe.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image_path = (
            self.data_dir / row["filepath"]
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        label = int(row["class_id"])

        if self.transform:
            image = self.transform(image)

        return image, label