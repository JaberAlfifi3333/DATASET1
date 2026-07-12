"""
augment_data.py
----------------
Expands a small "damaged" / "undamaged" image dataset using augmentation,
so the classifier has enough examples to learn from.

Usage:
    python augment_data.py --input data --output data_augmented --per_image 15

Expected input structure:
    data/
        damaged/      <- put your damaged/defect images here
        undamaged/    <- put your normal/healthy images here

Output structure (created automatically):
    data_augmented/
        damaged/      <- original + augmented damaged images
        undamaged/    <- original + augmented undamaged images
"""

import os
import argparse
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import random

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_image(path, size=(224, 224)):
    img = Image.open(path).convert("RGB")
    return img


def random_rotate(img):
    angle = random.uniform(-25, 25)
    return img.rotate(angle, expand=False, fillcolor=(0, 0, 0))


def random_flip(img):
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    if random.random() < 0.2:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
    return img


def random_brightness_contrast(img):
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.6, 1.4))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.3))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.7, 1.3))
    return img


def random_zoom_crop(img):
    w, h = img.size
    scale = random.uniform(0.8, 1.0)
    new_w, new_h = int(w * scale), int(h * scale)
    left = random.randint(0, w - new_w)
    top = random.randint(0, h - new_h)
    img = img.crop((left, top, left + new_w, top + new_h))
    return img.resize((w, h))


def random_blur_or_noise(img):
    choice = random.random()
    if choice < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.8)))
    elif choice < 0.6:
        arr = np.array(img).astype(np.int16)
        noise = np.random.normal(0, random.uniform(5, 15), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
    return img


def random_cutout(img):
    """Randomly blacks out a small patch - simulates occlusion/dirt on lens."""
    if random.random() < 0.3:
        arr = np.array(img)
        h, w, _ = arr.shape
        cut_h, cut_w = int(h * random.uniform(0.05, 0.15)), int(w * random.uniform(0.05, 0.15))
        y = random.randint(0, h - cut_h)
        x = random.randint(0, w - cut_w)
        arr[y:y + cut_h, x:x + cut_w] = random.randint(0, 60)
        img = Image.fromarray(arr)
    return img


def augment_once(img):
    img = random_rotate(img)
    img = random_flip(img)
    img = random_zoom_crop(img)
    img = random_brightness_contrast(img)
    img = random_blur_or_noise(img)
    img = random_cutout(img)
    return img


def process_class(input_dir, output_dir, per_image, size):
    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in os.listdir(input_dir) if f.lower().endswith(IMG_EXTS)]
    if not files:
        print(f"  [!] No images found in {input_dir}")
        return 0

    count = 0
    for fname in files:
        path = os.path.join(input_dir, fname)
        try:
            img = load_image(path, size)
        except Exception as e:
            print(f"  [!] Skipping {fname}: {e}")
            continue

        base = os.path.splitext(fname)[0]
        # Save the resized original too
        img_resized = img.resize(size)
        img_resized.save(os.path.join(output_dir, f"{base}_orig.jpg"), quality=95)
        count += 1

        for i in range(per_image):
            aug = augment_once(img_resized.copy())
            aug.save(os.path.join(output_dir, f"{base}_aug{i}.jpg"), quality=95)
            count += 1

    return count


def main():
    parser = argparse.ArgumentParser(description="Augment damaged/undamaged image dataset")
    parser.add_argument("--input", default="data", help="Input folder with damaged/ and undamaged/ subfolders")
    parser.add_argument("--output", default="data_augmented", help="Output folder for augmented dataset")
    parser.add_argument("--per_image", type=int, default=15, help="Number of augmented copies per original image")
    parser.add_argument("--size", type=int, default=224, help="Output image size (square)")
    args = parser.parse_args()

    classes = ["damaged", "undamaged"]
    total = 0
    for cls in classes:
        in_dir = os.path.join(args.input, cls)
        out_dir = os.path.join(args.output, cls)
        print(f"Processing class '{cls}' -> {in_dir}")
        n = process_class(in_dir, out_dir, args.per_image, (args.size, args.size))
        print(f"  -> {n} images written to {out_dir}")
        total += n

    print(f"\nDone. Total images generated: {total}")
    print("Next step: python train_model.py")


if __name__ == "__main__":
    main()
