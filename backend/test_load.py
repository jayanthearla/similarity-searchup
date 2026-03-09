import os

DATA_DIR = "../NEU Metal Surface Defects Data"
TEST_DIR = os.path.join(DATA_DIR, "test")

def get_class_from_path(path):
    return os.path.basename(os.path.dirname(path))

def load_test_data():
    image_paths = []
    classes = []
    for root, dirs, files in os.walk(TEST_DIR):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp')):
                path = os.path.join(root, file)
                image_paths.append(path)
                classes.append(get_class_from_path(path))
    return image_paths, classes

if __name__ == "__main__":
    image_paths, classes = load_test_data()
    print("Loaded %d images from %d classes" % (len(image_paths), len(set(classes))))
    print("Classes:", set(classes))