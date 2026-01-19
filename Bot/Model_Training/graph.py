import os
import yaml
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np

# Path ของ dataset
dataset_dir = "C:/Users/ACER/Documents/Project_end"
yaml_file = os.path.join(dataset_dir, "data.yaml")

# โหลด data.yaml
with open(yaml_file, "r", encoding="utf-8") as f:
    data_cfg = yaml.safe_load(f)

train_path = os.path.join(dataset_dir, data_cfg["train"])
val_path   = os.path.join(dataset_dir, data_cfg["val"])
test_path  = os.path.join(dataset_dir, data_cfg["test"])

def count_instances_per_class(label_path, num_classes):
    counter = [0] * num_classes
    if not os.path.exists(label_path):
        return counter
    for file in os.listdir(label_path):
        if file.endswith(".txt"):
            with open(os.path.join(label_path, file), "r") as f:
                lines = f.readlines()
                for line in lines:
                    class_id = int(line.strip().split()[0])
                    counter[class_id] += 1
    return counter

num_classes = len(data_cfg.get("names", {}))
train_counts = count_instances_per_class(os.path.join(train_path, "labels"), num_classes)
val_counts   = count_instances_per_class(os.path.join(val_path, "labels"), num_classes)
test_counts  = count_instances_per_class(os.path.join(test_path, "labels"), num_classes)

# สร้างกราฟด้วยสีแตกต่างกัน
def plot_class_distribution(counts, title):
    classes = list(range(len(counts)))
    # เลือก colormap
    colors = plt.cm.tab20(np.linspace(0, 1, len(classes)))  # 20 สีจาก tab20, ถ้าเกินจะวนซ้ำ
    
    plt.figure(figsize=(10,5))
    plt.bar(classes, counts, color=colors)
    plt.xticks(classes)
    plt.title(title)
    plt.ylabel("Instances")
    plt.xlabel("Class ID")
    
    for i, v in enumerate(counts):
        plt.text(i, v + 0.5, str(v), ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()

# วาดกราฟ
plot_class_distribution(train_counts, "Train Dataset - Instances per Class")
plot_class_distribution(val_counts, "Validation Dataset - Instances per Class")
plot_class_distribution(test_counts, "Test Dataset - Instances per Class")