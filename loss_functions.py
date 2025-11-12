# — Definimos Dice y F1 binario sobre la clase “1” —
import tensorflow.keras.backend as K
import tensorflow as tf

@tf.function
def dice_coef(y_true, y_pred, smooth=1e-6):
    """Coeficiente Dice optimizado usando operaciones TensorFlow nativas"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Aplanar tensores
    y_true_flat = tf.reshape(y_true, [-1])
    y_pred_flat = tf.reshape(y_pred, [-1])
    
    intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
    union = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat)
    
    return (2.0 * intersection + smooth) / (union + smooth)

@tf.function  
def dice_loss(y_true, y_pred):
    """Pérdida Dice optimizada"""
    return 1.0 - dice_coef(y_true, y_pred)

@tf.function
def binary_f1(y_true, y_pred, threshold=0.5):
    """F1 Score binario optimizado - NO usar K.round() durante entrenamiento"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Para métricas durante entrenamiento, usar predicciones suaves
    # Solo aplicar threshold en evaluación
    y_pred_binary = tf.where(y_pred > threshold, 1.0, 0.0)
    
    tp = tf.reduce_sum(y_true * y_pred_binary)
    fp = tf.reduce_sum((1.0 - y_true) * y_pred_binary)  
    fn = tf.reduce_sum(y_true * (1.0 - y_pred_binary))
    
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    
    return 2.0 * precision * recall / (precision + recall + 1e-7)

# Versión alternativa más rápida para F1 (sin threshold)
@tf.function
def soft_f1_score(y_true, y_pred):
    """F1 Score suave (sin threshold) - más rápido para entrenamiento"""
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    tp = tf.reduce_sum(y_true * y_pred)
    fp = tf.reduce_sum((1.0 - y_true) * y_pred)
    fn = tf.reduce_sum(y_true * (1.0 - y_pred))
    
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    
    return 2.0 * precision * recall / (precision + recall + 1e-7)

