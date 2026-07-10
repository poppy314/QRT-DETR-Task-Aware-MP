import json
import os

coco_root = r"D:\01_Projects\data\coco"

ann_path = os.path.join(coco_root, "annotations", "instances_val2017.json")
calib_dir = os.path.join(coco_root, "images", "calib32")
save_path = os.path.join(coco_root, "annotations", "instances_calib32.json")

with open(ann_path, "r") as f:
    coco = json.load(f)

# 读取calib32图片名
calib_images = set(os.listdir(calib_dir))

# 保留image
new_images = []
image_ids = set()
for img in coco["images"]:
    if img["file_name"] in calib_images:
        new_images.append(img)
        image_ids.add(img["id"])

# 保留annotation
new_annotations = []
for ann in coco["annotations"]:
    if ann["image_id"] in image_ids:
        new_annotations.append(ann)

new_coco = {
    "info": coco["info"],
    "licenses": coco["licenses"],
    "images": new_images,
    "annotations": new_annotations,
    "categories": coco["categories"]
}

with open(save_path, "w") as f:
    json.dump(new_coco, f)

print("DONE ->", save_path)
print("images:", len(new_images))
print("annotations:", len(new_annotations))