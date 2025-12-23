import matplotlib
matplotlib.use("Agg")
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adagrad
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from cancernet.cancernet import CancerNet 
from cancernet import config
from imutils import paths
import matplotlib.pyplot as plt
import numpy as np

NUM_EPOCHS = 40
INIT_LR = 1e-2
BS = 32

# Menghitung class weights
trainPaths = list(paths.list_images(config.TRAIN_PATH))
lenTrain = len(trainPaths)
lenVal = len(list(paths.list_images(config.VAL_PATH)))
lenTest = len(list(paths.list_images(config.TEST_PATH)))

print(f"[INFO] Jumlah Data Training: {lenTrain}")
print(f"[INFO] Jumlah Data Validation: {lenVal}")
print(f"[INFO] Jumlah Data Testing: {lenTest}")

# Mengambill label dari path folder
trainLabels = [int(p.split(os.path.sep)[-2]) for p in trainPaths]
trainLabels = to_categorical(trainLabels)
classTotals = trainLabels.sum(axis=0)
classWeight = classTotals.max() / classTotals

classWeightDict = {i: classWeight[i] for i in range(len(classWeight))}
print(f"[INFO] Class Weights: {classWeightDict}")

# Augmentasi Data (Image Data Generator)
trainAug = ImageDataGenerator(
    rescale=1/255.0,
    rotation_range=20,
    zoom_range=.05,
    width_shift_range=.1,
    height_shift_range=.1,
    shear_range=.05,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode="nearest"
)

valAug = ImageDataGenerator(rescale=1/255.0)

# Membuat Generator Data
trainGen = trainAug.flow_from_directory(
    config.TRAIN_PATH,
    class_mode = "categorical",
    target_size = (48, 48),
    color_mode = "rgb",
    shuffle = True,
    batch_size = BS   
)
valGen = valAug.flow_from_directory(
    config.VAL_PATH,
    class_mode = "categorical",
    target_size = (48, 48),
    color_mode = "rgb",
    shuffle = False,
    batch_size = BS   
)
testGen = valAug.flow_from_directory(
    config.TEST_PATH,
    class_mode = "categorical",
    target_size = (48, 48),
    color_mode = "rgb",
    shuffle = False,
    batch_size = BS   
)

# Inisialisasi model
print("[INFO] Mengompilasi Model...")
model = CancerNet.build(width=48, height=48, depth=3, classes=2)
opt = Adagrad(learning_rate=INIT_LR)
model.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])

# Training Model
print("[INFO] Mulai Trainig...")
M = model.fit(
    trainGen, 
    steps_per_epoch=lenTrain // BS,
    validation_data=valGen,
    validation_steps=lenVal // BS,
    class_weight=classWeightDict,
    epochs=NUM_EPOCHS
)

# Evaluasi Model
print("[INFO] Mengevaluasi Model...")
testGen.reset()
pred_indices = model.predict(testGen, steps=(lenTest // BS) + 1)
pred_indices = np.argmax(pred_indices, axis=1)
print(classification_report(testGen.classes, pred_indices, target_names=testGen.class_indices.keys()))

# Menghitung Confusion Matrix
cm = confusion_matrix(testGen.classes, pred_indices)
total = sum(sum(cm))
accuracy = (cm[0, 0] + cm[1, 1]) / total
specificity = cm[1, 1] / (cm[1, 0] + cm[1, 1])
sensitivity = cm[0, 0] / (cm[0, 0] + cm[0, 0])

print(cm)
print(f'Accuracy: {accuracy}')
print(f'Specificity: {specificity}')
print(f'Sensitivity: {sensitivity}')

# Plotting hasil training
print("[INFO] Menyimpan Plot...")
N = NUM_EPOCHS
plt.style.use("ggplot")
plt.figure()
plt.plot(np.arange(0, N), M.history["loss"], label="train_loss")
plt.plot(np.arange(0, N), M.history["val_loss"], label="val_loss")

plt.plot(np.arange(0, N), M.history["accuracy"], label="train_acc")
plt.plot(np.arange(0, N), M.history["val_accuracy"], label="val_acc")
plt.title("Training Loss and Accuracy on the IDC Dataset")
plt.xlabel("Epoch No.")
plt.ylabel("Loss/Accuracy")
plt.legend(loc="lower left")
plt.savefig('plot.png')
print("[INFO] Selesai! Cek file plot.png")