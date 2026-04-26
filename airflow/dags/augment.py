import os
import cv2
import albumentations as A
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def get_augmentation_pipeline():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5),
    ])

def augment_dataset(input_dir, output_dir, num_samples=2):
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    transform = get_augmentation_pipeline()

    logging.info(f"Augmenting data from {input_dir}...")

    for root, _, files in os.walk(input_path):
        for file in tqdm(files):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                img_path = os.path.join(root, file)
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Maintain class folders (ok/defective)
                rel_path = Path(root).relative_to(input_path)
                target_subdir = output_path / rel_path
                target_subdir.mkdir(parents=True, exist_ok=True)

                # Save original in augmented folder
                cv2.imwrite(str(target_subdir / f"orig_{file}"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

                # Generate augmented versions
                for i in range(num_samples):
                    augmented = transform(image=image)["image"]
                    aug_file_name = f"aug_{i}_{file}"
                    cv2.imwrite(str(target_subdir / aug_file_name), cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR))

if __name__ == "__main__":
    augment_dataset("data/processed", "data/augmented")