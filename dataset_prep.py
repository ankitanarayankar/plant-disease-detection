# dataset_prep.py
import random
from pathlib import Path
from PIL import Image

SRC_DIR = Path('raw_data')  # raw_data/<class>/*.jpg
OUT_DIR = Path('data')      # will contain train/ and val/
VAL_RATIO = 0.2
IMG_SIZE = (224, 224)

OUT_DIR.mkdir(exist_ok=True)
(OUT_DIR / 'train').mkdir(exist_ok=True)
(OUT_DIR / 'val').mkdir(exist_ok=True)

for cls_dir in SRC_DIR.iterdir():
    if not cls_dir.is_dir():
        continue
    cls = cls_dir.name
    images = [p for p in cls_dir.glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png')]
    if not images:
        continue
    random.shuffle(images)
    split = int(len(images) * (1 - VAL_RATIO))
    train_imgs = images[:split]
    val_imgs = images[split:]

    (OUT_DIR / 'train' / cls).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / 'val' / cls).mkdir(parents=True, exist_ok=True)

    for src_list, dst_base in [(train_imgs, OUT_DIR / 'train' / cls), (val_imgs, OUT_DIR / 'val' / cls)]:
        for p in src_list:
            try:
                im = Image.open(p).convert('RGB')
                im = im.resize(IMG_SIZE)
                dst = dst_base / p.name
                im.save(dst)
            except Exception as e:
                print('skip', p, e)

print('Dataset preparation done. Train and val folders are in ./data/')
