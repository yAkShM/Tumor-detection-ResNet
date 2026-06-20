import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as tf


class MRIDataset(Dataset):

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform

        self.image_paths = []
        self.labels = []

        # Exact standardized string names
        self.class_to_idx = {"Healthy": 0, "Glioma": 1, "Meningioma": 2, "Pituitary": 3}

        for class_name in self.class_to_idx.keys():
            class_dir = os.path.join(root_dir, class_name)

            if not os.path.exists(class_dir):
                continue

            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(class_dir, filename))
                    self.labels.append(self.class_to_idx[class_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert('L')

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


# Separate utility function to establish directories if not already present
def generate_mock_data(base_dir="mock_mri_data"):
    classes = ["Healthy", "Glioma", "Meningioma", "Pituitary"]
    for class_name in classes:
        dir_path = os.path.join(base_dir, class_name)
        os.makedirs(dir_path, exist_ok=True)  # Fixed typo: os.mkdirs -> os.makedirs

        for i in range(5):
            random_pixels = torch.randint(0, 256, (256, 256), dtype=torch.uint8).numpy()
            img = Image.fromarray(random_pixels, mode='L')
            file_name = f"scan_{i:04d}.png"
            img.save(os.path.join(dir_path, file_name))
            
    print(f"Success! 4-Class directory structure verified at: ./{base_dir}/")


if __name__ == "__main__":
    # Ensure folders exist first
    generate_mock_data("mock_mri_data")
    
    train_transforms = tf.Compose([
        tf.Resize((224, 224)),       
        tf.RandomHorizontalFlip(),   
        tf.RandomRotation(15),       
        tf.ToTensor(),               
        tf.Normalize(mean=[0.5], std=[0.5]) 
    ])

    data_dir = "mock_mri_data"

    if os.path.exists(data_dir):
        # Using a distinct lowercase variable name 'dataset' to avoid naming clashes
        dataset = MRIDataset(root_dir=data_dir, transform=train_transforms)
        print(f"Total multi-class samples loaded into pipeline: {len(dataset)}")

        # Nested safely inside the folder confirmation block
        data_loader = DataLoader(
            dataset,
            batch_size=4,
            shuffle=True,
            num_workers=0
        )

        for images, labels in data_loader:
            print("\n--- 4-Class Pipeline Verification Success ---")
            print(f"Images Batch Shape : {images.shape}")  # Expected: [4, 1, 224, 224]
            print(f"Labels Batch Shape : {labels.shape}")  # Expected: [4]
            print(f"Associated Labels  : {labels}")        
            break
    else:
        print(f"Directory '{data_dir}' not found!")