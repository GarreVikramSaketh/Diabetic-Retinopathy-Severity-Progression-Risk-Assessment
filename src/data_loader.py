import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms

class DRDataset(Dataset):
    def __init__(self, df, img_dir):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir

        self.features = [
            'age','sex','dm_time','insulin','oraltreatment_dm',
            'systemic_hypertension','insurance','educational_level',
            'alcohol_consumption','smoking','obesity',
            'vascular_disease','acute_myocardial_infarction',
            'nephropathy','neuropathy','diabetic_foot'
        ]

        self.transform = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img = Image.open(os.path.join(self.img_dir,row['file'])).convert("RGB")
        img = self.transform(img)

        clin = torch.tensor(row[self.features].values.astype(float), dtype=torch.float32)
        label = torch.tensor(row['label'], dtype=torch.long)

        return img, clin, label