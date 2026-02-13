import os
import shutil
from torchvision.datasets import CIFAR10
from torchvision import transforms
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from config import DATA_DIR, TRAIN_DIR, VAL_DIR

def create_dirs():
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)

def save_images(dataset, indices, root_dir):
    for idx in tqdm(indices):
        img, label = dataset[idx]
        class_name = dataset.classes[label]

        class_path = os.path.join(root_dir, class_name)
        os.makedirs(class_path, exist_ok=True)

        img.save(os.path.join(class_path, f"{idx}.png"))

def main():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)

    create_dirs()

    dataset = CIFAR10(root="./", train=True, download=True)

    indices = list(range(len(dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=0.2, random_state=42)

    print("Saving training images...")
    save_images(dataset, train_idx, TRAIN_DIR)

    print("Saving validation images...")
    save_images(dataset, val_idx, VAL_DIR)

    print("Dataset prepared successfully.")

if __name__ == "__main__":
    main()