# ==============================================================================
# TumorAI XAI: Google Colab T4 GPU Training + Validation Ensemble Search (Exp 2)
# ==============================================================================
# How to use in Google Colab:
# 1. Open https://colab.research.google.com
# 2. Upload TumorAI_Colab_Retrain_And_Validate.ipynb (or paste this script)
# 3. Runtime -> Change runtime type -> T4 GPU
# 4. Upload colab_mri_dataset.zip (161 MB) into Colab Files (or Google Drive root)
# 5. Run all cells! Download trained_models_for_windows.zip when finished.
# ==============================================================================

import os
import json
import time
import shutil
import zipfile
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications import VGG16, ResNet50, EfficientNetB0
from tensorflow.keras.layers import Input, Rescaling, Flatten, GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

CLASSES = ['glioma', 'meningioma', 'pituitary', 'notumor']
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 25

print("TensorFlow:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices('GPU'))

# ------------------------------------------------------------------------------
# 1. LOCATE & EXTRACT colab_mri_dataset.zip
# ------------------------------------------------------------------------------
ZIP_CANDIDATES = [
    '/content/colab_mri_dataset.zip',
    'colab_mri_dataset.zip',
    '/content/drive/MyDrive/colab_mri_dataset.zip',
]

valid_zip_candidates = []
for p in ZIP_CANDIDATES:
    if os.path.exists(p):
        if zipfile.is_zipfile(p):
            valid_zip_candidates.append(p)
        else:
            print(f"Warning: '{p}' exists but is not a valid/complete zip file. Removing it...")
            try:
                os.remove(p)
            except Exception:
                pass

zip_path = next(iter(valid_zip_candidates), None)
if zip_path is None:
    try:
        from google.colab import files
        print("colab_mri_dataset.zip not found. Tip: For 161 MB, Google Drive upload is more reliable than browser upload.")
        uploaded = files.upload()
        uploaded_file = list(uploaded.keys())[0]
        if zipfile.is_zipfile(uploaded_file):
            zip_path = uploaded_file
        else:
            raise zipfile.BadZipFile("Uploaded file is incomplete/not a valid zip. Please upload to Google Drive (MyDrive/colab_mri_dataset.zip) and mount Drive in Cell 1.")
    except Exception as e:
        raise FileNotFoundError(
            "Please upload 'colab_mri_dataset.zip' to Google Drive root (MyDrive/colab_mri_dataset.zip) and run Cell 1, or upload directly to /content/."
        ) from e

DATA_DIR = 'extracted_mri_data'
if not os.path.exists(os.path.join(DATA_DIR, 'mri', 'Training')):
    print(f"Extracting {zip_path} -> {DATA_DIR} ...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(DATA_DIR)
print("Dataset extracted cleanly.")

with open(os.path.join(DATA_DIR, 'train_val_split_manifest.json'), 'r', encoding='utf-8') as fp:
    manifest = json.load(fp)
assert manifest['classes'] == CLASSES, f"Class mismatch: {manifest['classes']} != {CLASSES}"

# ------------------------------------------------------------------------------
# 2. LOAD DATA ARRAYS IN RAM (128x128 RGB [0, 1], EXACT PAPER PREPROCESSING)
# ------------------------------------------------------------------------------
def load_from_rel_list(base_dir, rel_paths):
    X, y, paths = [], [], []
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    for rel in rel_paths:
        cls_name = rel.split('/')[0]
        full_p = os.path.join(base_dir, rel)
        img = cv2.imread(full_p)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, IMG_SIZE).astype(np.float32) / 255.0
        X.append(img)
        y.append(class_to_idx[cls_name])
        paths.append(rel)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), paths

def load_testing_dir(test_dir):
    X, y, paths = [], [], []
    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    for cls_name in CLASSES:
        cls_dir = os.path.join(test_dir, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            full_p = os.path.join(cls_dir, fname)
            img = cv2.imread(full_p)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, IMG_SIZE).astype(np.float32) / 255.0
            X.append(img)
            y.append(class_to_idx[cls_name])
            paths.append(f"{cls_name}/{fname}")
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), paths

train_root = os.path.join(DATA_DIR, 'mri', 'Training')
test_root = os.path.join(DATA_DIR, 'mri', 'Testing')

X_train, y_train_idx, train_paths = load_from_rel_list(train_root, manifest['train'])
X_val, y_val_idx, val_paths = load_from_rel_list(train_root, manifest['val'])
X_test, y_test_idx, test_paths = load_testing_dir(test_root)

y_train_oh = tf.keras.utils.to_categorical(y_train_idx, num_classes=len(CLASSES))
y_val_oh = tf.keras.utils.to_categorical(y_val_idx, num_classes=len(CLASSES))

print(f"Shapes -> X_train: {X_train.shape} | X_val: {X_val.shape} | X_test: {X_test.shape}")

cw_vals = compute_class_weight('balanced', classes=np.unique(y_train_idx), y=y_train_idx)
class_weights = dict(enumerate(cw_vals))
print("Class weights:", class_weights)

# Brightness & contrast augmentation ONLY (no flips/rotations per Paper Sec 3.1)
rng_aug = np.random.RandomState(SEED)

def train_tf_dataset(X, y_oh, batch_size=32):
    ds = tf.data.Dataset.from_tensor_slices((X, y_oh))
    ds = ds.shuffle(len(X), seed=SEED, reshuffle_each_iteration=True)

    def augment(img, label):
        # Brightness factor ~[0.8, 1.2] and contrast factor [0.8, 1.2]
        delta = tf.random.uniform([], -0.15, 0.15)
        img = tf.image.adjust_brightness(img, delta)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds

# ------------------------------------------------------------------------------
# 3. ARCHITECTURE BUILDERS (100% COMPATIBLE WITH TUMORAI APP [0, 1] INPUTS)
# ------------------------------------------------------------------------------
def build_model(arch):
    inputs = Input(shape=(128, 128, 3))
    arch = arch.lower().strip()

    if arch == 'vgg16':
        base = VGG16(weights='imagenet', include_top=False, input_tensor=inputs)
        x = Flatten(name='flatten')(base.output)
        x = Dropout(0.3, name='dropout_1')(x)
        x = Dense(128, activation='relu', name='dense_1')(x)
        x = Dropout(0.2, name='dropout_2')(x)
        outputs = Dense(len(CLASSES), activation='softmax', name='dense_output')(x)
        return Model(inputs=inputs, outputs=outputs, name='vgg16_brain_tumor')

    elif arch == 'resnet50':
        # Rescaling [0,1] -> [0,255] + ImageNet channel shift helps ResNet50 converge reliably
        base = ResNet50(weights='imagenet', include_top=False, input_tensor=inputs)
        x = GlobalAveragePooling2D(name='avg_pool')(base.output)
        x = Dropout(0.3, name='dropout_1')(x)
        x = Dense(128, activation='relu', name='dense_1')(x)
        outputs = Dense(len(CLASSES), activation='softmax', name='dense_output')(x)
        return Model(inputs=inputs, outputs=outputs, name='resnet50_brain_tumor')

    elif arch == 'efficientnetb0':
        # EfficientNetB0 has internal Rescaling(1/255); scale [0,1] -> [0,255] first
        scaled = Rescaling(255.0, name='scale_0_255')(inputs)
        base = EfficientNetB0(weights='imagenet', include_top=False, input_tensor=scaled)
        x = GlobalAveragePooling2D(name='avg_pool')(base.output)
        x = Dropout(0.3, name='dropout_1')(x)
        x = Dense(128, activation='relu', name='dense_1')(x)
        outputs = Dense(len(CLASSES), activation='softmax', name='dense_output')(x)
        return Model(inputs=inputs, outputs=outputs, name='efficientnetb0_brain_tumor')

    else:
        raise ValueError(arch)

# ------------------------------------------------------------------------------
# 4. TRAIN ALL 3 BACKBONES ON 85% TRAINING SPLIT ONLY
# ------------------------------------------------------------------------------
os.makedirs('trained_models', exist_ok=True)
val_probs = {}
test_probs = {}
summary = {'classes': CLASSES, 'train_count': int(len(X_train)), 'val_count': int(len(X_val)), 'test_count': int(len(X_test)), 'models': {}}

train_ds = train_tf_dataset(X_train, y_train_oh, batch_size=BATCH_SIZE)

for arch in ['vgg16', 'resnet50', 'efficientnetb0']:
    print(f"\n==================== TRAINING {arch.upper()} ====================")
    model = build_model(arch)
    lr = 5e-5 if arch == 'vgg16' else 1e-4
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    best_h5 = f"trained_models/{arch}_best.h5"
    callbacks = [
        ModelCheckpoint(best_h5, monitor='val_accuracy', save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=6, restore_best_weights=True, verbose=1),
    ]

    t0 = time.time()
    hist = model.fit(
        train_ds,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    train_sec = time.time() - t0

    # Ensure best checkpoint is loaded & save weights-only backup too
    model = tf.keras.models.load_model(best_h5, compile=False)
    model.save_weights(f"trained_models/{arch}_best.weights.h5")
    if arch == 'vgg16':
        shutil.copy2(best_h5, "trained_models/model.h5")

    vp = model.predict(X_val, batch_size=BATCH_SIZE, verbose=0)
    tp = model.predict(X_test, batch_size=BATCH_SIZE, verbose=0)
    val_probs[arch] = vp
    test_probs[arch] = tp

    val_acc = float(accuracy_score(y_val_idx, np.argmax(vp, axis=1)))
    test_acc = float(accuracy_score(y_test_idx, np.argmax(tp, axis=1)))
    prec, rec, f1, _ = precision_recall_fscore_support(y_test_idx, np.argmax(tp, axis=1), average='weighted', zero_division=0)
    print(f"--> {arch.upper()} Done in {train_sec:.1f}s | Val Acc: {val_acc*100:.2f}% | Test Acc: {test_acc*100:.2f}% | Test F1: {f1*100:.2f}%")

    summary['models'][arch] = {
        'train_seconds': round(train_sec, 2),
        'val_accuracy': round(val_acc, 4),
        'test_accuracy': round(test_acc, 4),
        'test_precision': round(float(prec), 4),
        'test_recall': round(float(rec), 4),
        'test_f1': round(float(f1), 4),
        'params': int(model.count_params())
    }

# ------------------------------------------------------------------------------
# 5. EXPERIMENT 2: VALIDATION-BASED ENSEMBLE WEIGHT OPTIMIZATION
# ------------------------------------------------------------------------------
print("\n==================== ENSEMBLE WEIGHT OPTIMIZATION (ON VALIDATION SET ONLY) ====================")
best_w = None
best_val_acc = -1.0
grid_records = []

for w_vgg in np.round(np.arange(0.0, 1.01, 0.05), 2):
    for w_res in np.round(np.arange(0.0, 1.01 - w_vgg + 1e-9, 0.05), 2):
        w_eff = round(float(1.0 - w_vgg - w_res), 2)
        if w_eff < -1e-6:
            continue
        w_eff = max(0.0, w_eff)
        ens_val = (
            w_vgg * val_probs['vgg16']
            + w_res * val_probs['resnet50']
            + w_eff * val_probs['efficientnetb0']
        )
        acc = float(accuracy_score(y_val_idx, np.argmax(ens_val, axis=1)))
        grid_records.append((w_vgg, w_res, w_eff, acc))
        if acc > best_val_acc:
            best_val_acc = acc
            best_w = (float(w_vgg), float(w_res), float(w_eff))

print(f"Selected Optimal Weights (from Validation): VGG16={best_w[0]}, ResNet50={best_w[1]}, EffNetB0={best_w[2]} | Val Acc={best_val_acc*100:.2f}%")

# Evaluate fixed baseline [0.50, 0.25, 0.25] vs optimized weights ONCE on untouched Testing/
ens_test_fixed = 0.50 * test_probs['vgg16'] + 0.25 * test_probs['resnet50'] + 0.25 * test_probs['efficientnetb0']
ens_test_opt = best_w[0] * test_probs['vgg16'] + best_w[1] * test_probs['resnet50'] + best_w[2] * test_probs['efficientnetb0']

acc_fixed = float(accuracy_score(y_test_idx, np.argmax(ens_test_fixed, axis=1)))
acc_opt = float(accuracy_score(y_test_idx, np.argmax(ens_test_opt, axis=1)))
prec_opt, rec_opt, f1_opt, _ = precision_recall_fscore_support(y_test_idx, np.argmax(ens_test_opt, axis=1), average='weighted', zero_division=0)

print(f"Untouched Test Set (N={len(y_test_idx)}):")
print(f"  Fixed [0.50, 0.25, 0.25] Test Acc : {acc_fixed*100:.2f}%")
print(f"  Optimized {best_w} Test Acc : {acc_opt*100:.2f}% | F1: {f1_opt*100:.2f}%")

summary['ensemble_fixed_050_025_025_test_acc'] = round(acc_fixed, 4)
summary['ensemble_optimized_weights'] = {'vgg16': best_w[0], 'resnet50': best_w[1], 'efficientnetb0': best_w[2]}
summary['ensemble_optimized_val_acc'] = round(best_val_acc, 4)
summary['ensemble_optimized_test_acc'] = round(acc_opt, 4)
summary['ensemble_optimized_test_f1'] = round(float(f1_opt), 4)

with open('trained_models/colab_experiment2_summary.json', 'w', encoding='utf-8') as fp:
    json.dump(summary, fp, indent=2)

np.savez_compressed(
    'trained_models/val_and_test_predictions.npz',
    y_val=y_val_idx,
    y_test=y_test_idx,
    val_vgg=val_probs['vgg16'],
    val_res=val_probs['resnet50'],
    val_eff=val_probs['efficientnetb0'],
    test_vgg=test_probs['vgg16'],
    test_res=test_probs['resnet50'],
    test_eff=test_probs['efficientnetb0'],
    val_paths=np.array(val_paths),
    test_paths=np.array(test_paths),
)

# ------------------------------------------------------------------------------
# 6. PACKAGE FOR WINDOWS DOWNLOAD
# ------------------------------------------------------------------------------
out_zip = 'trained_models_for_windows.zip'
with zipfile.ZipFile(out_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
    for fname in sorted(os.listdir('trained_models')):
        zf.write(os.path.join('trained_models', fname), fname)

print(f"\nALL DONE! Created {out_zip} ({os.path.getsize(out_zip)/(1024*1024):.2f} MB)")
try:
    from google.colab import files
    files.download(out_zip)
except Exception:
    print("Download 'trained_models_for_windows.zip' from the Colab Files panel on the left.")
