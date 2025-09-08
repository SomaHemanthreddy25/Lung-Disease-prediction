import os
import shutil
import random

# Source and destination paths
source_dir = "dataset"  # Your original dataset directory
dest_base_dir = "dataset"  # Where client directories will be created
classes = ["COVID", "Viral Pneumonia"]
num_clients = 5

# Create client directories
for client_id in range(num_clients):
    client_dir = os.path.join(dest_base_dir, f"client_{client_id}")
    os.makedirs(client_dir, exist_ok=True)
    for split in ["train", "val"]:
        os.makedirs(os.path.join(client_dir, split), exist_ok=True)
        for cls in classes:
            os.makedirs(os.path.join(client_dir, split, cls), exist_ok=True)

# Function to split images across clients
def split_images(source_class_dir, dest_class_dirs, images_per_client):
    images = [f for f in os.listdir(source_class_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    random.shuffle(images)
    for i in range(num_clients):
        client_images = images[i * images_per_client:(i + 1) * images_per_client]
        if i == num_clients - 1:  # Last client gets remaining images
            client_images = images[i * images_per_client:]
        for img in client_images:
            source_path = os.path.join(source_class_dir, img)
            dest_path = os.path.join(dest_class_dirs[i], img)  # Copy image directly
            shutil.copy(source_path, dest_path)

# Calculate approximate images per client
covid_images = len(os.listdir(os.path.join(source_dir, "train", "COVID")))
pneumonia_images = len(os.listdir(os.path.join(source_dir, "train", "Viral Pneumonia")))
covid_per_client = covid_images // num_clients
pneumonia_per_client = pneumonia_images // num_clients

# Split the training data
for cls, total_images, per_client in [("COVID", covid_images, covid_per_client), ("Viral Pneumonia", pneumonia_images, pneumonia_per_client)]:
    source_path = os.path.join(source_dir, "train", cls)
    dest_paths = [os.path.join(dest_base_dir, f"client_{i}", "train", cls) for i in range(num_clients)]
    split_images(source_path, dest_paths, per_client)

# Split the validation data
for cls in classes:
    source_val_path = os.path.join(source_dir, "val", cls)
    if os.path.exists(source_val_path):
        val_images = [f for f in os.listdir(source_val_path) if f.endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(val_images)
        val_per_client = len(val_images) // num_clients
        dest_val_paths = [os.path.join(dest_base_dir, f"client_{i}", "val", cls) for i in range(num_clients)]
        split_images(source_val_path, dest_val_paths, val_per_client)

print("Data splitting complete for 5 clients!")