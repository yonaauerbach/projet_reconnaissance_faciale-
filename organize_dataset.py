# organize_dataset.py
import os
import shutil
from pathlib import Path
from collections import defaultdict

def organize_dataset(source_dir, output_dir):
    splits = ['train', 'val', 'test']
    for split in splits:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)

    images_by_class = defaultdict(list)
    for file in os.listdir(source_dir):
        file_path = os.path.join(source_dir, file)
        if not os.path.isfile(file_path) or '-' not in file:
            continue
        class_name = file.split('-')[0]
        images_by_class[class_name].append(file_path)

    for class_name, images in images_by_class.items():
        images.sort()
        n = len(images)

        # Répartition par défaut 5/7 train, 1/7 val, 1/7 test
        n_train = int(n * 5 / 7)
        n_val   = int(n * 1 / 7)
        n_test  = n - n_train - n_val

        # Forcer au moins une image dans chaque split quand possible
        if n >= 3:
            if n_val == 0:
                n_val = 1
                n_test = max(0, n_test - 1)
            if n_test == 0:
                n_test = 1
                n_train = max(0, n_train - 1)
        elif n == 2:
            n_train, n_val, n_test = 1, 1, 0
        elif n == 1:
            n_train, n_val, n_test = 1, 0, 0

        # S'assurer que la somme est cohérente
        if n_train + n_val + n_test != n:
            n_test = n - n_train - n_val
            if n_test < 0:
                n_test = 0

        # Créer les sous-dossiers pour chaque split
        os.makedirs(os.path.join(output_dir, 'train', class_name), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'val', class_name), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'test', class_name), exist_ok=True)

        for i, img_path in enumerate(images):
            filename = os.path.basename(img_path)
            if i < n_train:
                dst = os.path.join(output_dir, 'train', class_name, filename)
            elif i < n_train + n_val:
                dst = os.path.join(output_dir, 'val', class_name, filename)
            else:
                dst = os.path.join(output_dir, 'test', class_name, filename)
            shutil.copy(img_path, dst)

    print("✅ Dataset ready!")

if __name__ == "__main__":
    organize_dataset("Faces", "Dataset")