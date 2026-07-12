"""
train_model.py
---------------
Trains a binary "damaged" vs "undamaged" classifier using transfer learning
(MobileNetV2 pretrained on ImageNet). Transfer learning is used specifically
because the dataset is small - training a CNN from scratch would overfit.

Usage:
    python train_model.py --data data_augmented --epochs 15

Outputs:
    model/defect_model.h5     <- trained Keras model
    model/labels.json         <- class index mapping
    model/training_history.png
"""

import os
import json
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def build_model(input_shape=(224, 224, 3)):
    base = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
    base.trainable = False  # freeze pretrained backbone since our dataset is small

    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation="relu")(x)
    x = Dropout(0.2)(x)
    output = Dense(1, activation="sigmoid")(x)  # binary: damaged=1, undamaged=0

    model = Model(inputs=base.input, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")],
    )
    return model, base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data_augmented")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--fine_tune", action="store_true",
                         help="Unfreeze top layers of backbone for a fine-tuning pass")
    args = parser.parse_args()

    os.makedirs("model", exist_ok=True)

    datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        validation_split=0.2,
    )

    train_gen = datagen.flow_from_directory(
        args.data,
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="binary",
        subset="training",
        shuffle=True,
        classes=["undamaged", "damaged"],  # undamaged=0, damaged=1
    )

    val_gen = datagen.flow_from_directory(
        args.data,
        target_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        class_mode="binary",
        subset="validation",
        shuffle=False,
        classes=["undamaged", "damaged"],
    )

    print("Class indices:", train_gen.class_indices)
    with open("model/labels.json", "w") as f:
        json.dump(train_gen.class_indices, f)

    model, base = build_model((args.img_size, args.img_size, 3))

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    if args.fine_tune:
        print("\nFine-tuning: unfreezing top layers of backbone...")
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="binary_crossentropy",
            metrics=["accuracy"],
        )
        history_ft = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=max(5, args.epochs // 2),
            callbacks=callbacks,
        )

    model.save("model/defect_model.h5")
    print("\nModel saved to model/defect_model.h5")

    # Plot training curves
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train_acc")
    plt.plot(history.history["val_accuracy"], label="val_acc")
    plt.title("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train_loss")
    plt.plot(history.history["val_loss"], label="val_loss")
    plt.title("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("model/training_history.png")
    print("Training curves saved to model/training_history.png")


if __name__ == "__main__":
    main()
