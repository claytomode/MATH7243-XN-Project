"""Model builders (TensorFlow is imported lazily so sklearn-only code doesn't need it)."""

from __future__ import annotations


def build_cnn(input_shape=(64, 64, 4), n_outputs: int = 7, multilabel: bool = False, lr: float = 1e-4):
    """The notebook's best model ("CNN attempt 2": 3 conv blocks, He init, Adam 1e-4).

    ``multilabel=True`` swaps the softmax for 5 independent sigmoid outputs.
    """
    import tensorflow as tf
    from tensorflow.keras import layers

    def block(filters):
        return [
            layers.Conv2D(filters, 3, padding="same", activation="relu", kernel_initializer="he_normal"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
        ]

    model = tf.keras.Sequential(
        [
            layers.Input(shape=input_shape),
            *block(32), *block(64), *block(128),
            # GAP instead of Flatten keeps the head small at 128-256 px.
            layers.GlobalAveragePooling2D() if input_shape[0] > 64 else layers.Flatten(),
            layers.Dense(256, activation="relu", kernel_initializer="he_normal"),
            layers.Dropout(0.5),
            layers.Dense(n_outputs, activation="sigmoid" if multilabel else "softmax"),
        ],
        name="cnn",
    )
    if multilabel:
        loss, metrics = "binary_crossentropy", [tf.keras.metrics.AUC(multi_label=True, name="auc")]
    else:
        loss, metrics = "sparse_categorical_crossentropy", ["accuracy"]
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr), loss=loss, metrics=metrics)
    return model


def build_finetune_classifier(n_classes: int = 7, size: int = 224, dropout: float = 0.3):
    """ImageNet EfficientNetB0 + dropout + softmax head. Input: float 0..255 RGB.

    Train in two stages: ``model.backbone.trainable = False`` first (head only),
    then unfreeze everything except BatchNorm at a lower learning rate.
    """
    import tensorflow as tf

    base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", pooling="avg",
                                                input_shape=(size, size, 3))
    inp = tf.keras.Input((size, size, 3))
    x = tf.keras.layers.Dropout(dropout)(base(inp))
    out = tf.keras.layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inp, out, name="effb0_classifier")
    model.backbone = base
    return model


def unfreeze_except_bn(backbone) -> None:
    """Make a pretrained backbone trainable but keep BatchNorm frozen (standard fine-tuning)."""
    import tensorflow as tf

    backbone.trainable = True
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
