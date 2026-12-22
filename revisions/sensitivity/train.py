"""Train one of the reported LSTM configurations in a separate directory."""

import argparse
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from evaluate import ROOT, PATHWAYS, configurations, prepare, read_segments


def train(key, name, destination):
    options = {setting[0]: setting for setting in configurations(key)}
    if name not in options:
        raise ValueError(f"Choose a configuration for {key}: {', '.join(options)}")
    _, length, fast, slow = options[name]
    seed = int(name[5:]) if name.startswith("seed_") else 42
    tf.config.experimental.enable_op_determinism()
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

    sets = read_segments(ROOT / "data")
    data, scale = prepare(sets, key, length, fast, slow, ["training", "validation"])
    layers = keras.layers
    inputs = layers.Input(
        shape=data["training"][0].shape[1:],
        name="sensor_history" if key == "bme280_input" else "controller_history",
    )
    x = layers.LSTM(110, kernel_regularizer=keras.regularizers.l2(1e-5), name="lstm")(
        inputs
    )
    x = layers.BatchNormalization(name="batch_normalization")(x)
    x = layers.Dropout(0.2, name="dropout")(x)
    x = layers.Dense(16, activation="relu", name="dense_relu")(x)
    model = keras.Model(
        inputs, layers.Dense(1, name="T_P1_scaled")(x), name=key + "_lstm"
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss=keras.losses.Huber(delta=1.0),
        metrics=[keras.metrics.MeanAbsoluteError(name="mae")],
    )

    def dataset(split):
        x, y = data[split]
        target = (
            scale.transform(y.astype(float).reshape(-1, 1)).ravel().astype("float32")
        )
        ds = tf.data.Dataset.from_tensor_slices((x, target))
        if split == "training":
            ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)
        options = tf.data.Options()
        options.experimental_deterministic = True
        return ds.batch(896).prefetch(tf.data.AUTOTUNE).with_options(options)

    destination.mkdir(parents=True, exist_ok=False)
    callbacks = keras.callbacks
    model.fit(
        dataset("training"),
        validation_data=dataset("validation"),
        epochs=100,
        callbacks=[
            callbacks.TerminateOnNaN(),
            callbacks.ModelCheckpoint(
                destination / f"{key}_{name}.keras",
                monitor="val_loss",
                mode="min",
                save_best_only=True,
            ),
            callbacks.ReduceLROnPlateau(
                monitor="val_loss", mode="min", factor=0.5, patience=4, min_lr=1e-6
            ),
            callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=7, restore_best_weights=True
            ),
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pathway", choices=PATHWAYS)
    parser.add_argument("configuration")
    parser.add_argument("destination", type=Path, help="New output directory")
    args = parser.parse_args()
    train(args.pathway, args.configuration, args.destination)
