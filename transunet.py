import tensorflow as tf
from tensorflow.keras import layers, Model


def conv_block(x, filters, dropout_rate=0.1):
    # Primera Conv→BN→ReLU
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    # Segunda Conv→BN→ReLU
    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    return layers.Dropout(dropout_rate)(x)

def transformer_block(x, num_heads, embed_dim, mlp_dim, dropout_rate=0.1):
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(x, x)
    attn = layers.Dropout(dropout_rate)(attn)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn)

    mlp = layers.Dense(mlp_dim, activation="gelu")(x)
    mlp = layers.Dropout(dropout_rate)(mlp)
    mlp = layers.Dense(embed_dim)(mlp)
    mlp = layers.Dropout(dropout_rate)(mlp)
    return layers.LayerNormalization(epsilon=1e-6)(x + mlp)

def build_transunet(
    input_shape=(256,256,3),
    num_classes=2,  # ✅ NUEVO: Parámetro para número de clases
    encoder_filters=[16,32,64],
    transformer_layers=1,
    num_heads=2,
    embed_dim=64,
    mlp_dim=128,
    dropout_rate=0.1
):
    """
    Construye TransUNet compatible con segmentación binaria y multiclase.
    
    Args:
        input_shape: Forma de entrada (H, W, C)
        num_classes: Número de clases (2=binario, 3=tres clases, etc.)
        encoder_filters: Filtros para cada nivel del encoder
        transformer_layers: Número de capas transformer
        num_heads: Número de cabezas de atención
        embed_dim: Dimensión de embedding
        mlp_dim: Dimensión del MLP en transformer
        dropout_rate: Tasa de dropout
    
    Returns:
        Model: Modelo TransUNet
    """
    inputs = layers.Input(input_shape)
    skips = []; x = inputs
    
    # Encoder
    for f in encoder_filters:
        x = conv_block(x, f, dropout_rate)
        skips.append(x)
        x = layers.MaxPool2D()(x)

    # Patch-Embedding + Positional
    h, w, c = x.shape[1:]
    n_patches = h*w
    x = layers.Reshape((n_patches, c))(x)
    x = layers.Dense(embed_dim)(x)
    pos_idx   = tf.range(n_patches, dtype=tf.int32)
    pos_emb   = layers.Embedding(n_patches, embed_dim)(pos_idx)
    pos_emb   = tf.expand_dims(pos_emb, 0)
    x = layers.Add()([x, pos_emb])

    # Transformer
    for _ in range(transformer_layers):
        x = transformer_block(x, num_heads, embed_dim, mlp_dim, dropout_rate)

    # Decoder
    x = layers.Reshape((h, w, embed_dim))(x)
    for i, f in enumerate(reversed(encoder_filters)):
        x = layers.UpSampling2D()(x)
        skip = skips[-i-1]
        if skip.shape[-1] != x.shape[-1]:
            skip = layers.Conv2D(x.shape[-1], 1, padding="same")(skip)
        x = layers.Concatenate()([x, skip])
        x = conv_block(x, f, dropout_rate)
        x = conv_block(x, f, dropout_rate)

    # ✅ NUEVA: Capa de salida adaptativa
    if num_classes == 2:
        # Segmentación binaria: 1 canal + sigmoid
        outputs = layers.Conv2D(1, 1, activation="sigmoid", dtype='float32')(x)
    else:
        # Segmentación multiclase: N canales + softmax
        outputs = layers.Conv2D(num_classes, 1, activation="softmax", dtype='float32')(x)

    return Model(inputs, outputs, name=f"TransUNet_{num_classes}classes")

