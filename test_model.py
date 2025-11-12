#!/usr/bin/env python3
"""
Script de prueba para verificar que el modelo de segmentación carga correctamente
y puede procesar imágenes.
"""

import os
import sys
import numpy as np
import cv2
import tensorflow as tf
from tensorflow import keras

print("="*80)
print("TEST DEL MODELO DE SEGMENTACIÓN")
print("="*80)

# Configuración
MODEL_PATH = "/home/carlos/Documents/croper_Opencv/transunet_3class.keras"
TEST_IMAGE_PATH = "/home/carlos/Documents/data/crude/batch_000001F/20251106T080431055.jpg"

print(f"\nTensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")
print(f"NumPy version: {np.__version__}")

# Custom objects para el modelo
def dice_coef(y_true, y_pred, smooth=1e-6):
    y_true_f = tf.keras.backend.flatten(y_true)
    y_pred_f = tf.keras.backend.flatten(y_pred)
    intersection = tf.keras.backend.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (tf.keras.backend.sum(y_true_f) + tf.keras.backend.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred, smooth=1e-6):
    return 1 - dice_coef(y_true, y_pred, smooth)

custom_objects = {
    'dice_loss': dice_loss,
    'dice_coef': dice_coef,
}

# 1. Cargar modelo
print("\n" + "="*80)
print("1. CARGANDO MODELO")
print("="*80)

try:
    print(f"Cargando desde: {MODEL_PATH}")

    # Intentar cargar sin compilar (solo arquitectura + pesos)
    print("Intentando cargar modelo sin compilar...")
    model = keras.models.load_model(MODEL_PATH, compile=False)

    print("✅ Modelo cargado exitosamente (sin compilar)")
    print(f"   Input shape: {model.input_shape}")
    print(f"   Output shape: {model.output_shape}")
    print("   Nota: Modelo cargado solo para inferencia (no se requiere compilación)")
except Exception as e:
    print(f"⚠️  Error cargando sin compilar: {e}")
    print("\nIntentando con custom_objects...")

    try:
        model = keras.models.load_model(MODEL_PATH, custom_objects=custom_objects)
        print("✅ Modelo cargado exitosamente con custom_objects")
        print(f"   Input shape: {model.input_shape}")
        print(f"   Output shape: {model.output_shape}")
    except Exception as e2:
        print(f"❌ Error cargando modelo: {e2}")
        sys.exit(1)

# 2. Cargar imagen de prueba
print("\n" + "="*80)
print("2. CARGANDO IMAGEN DE PRUEBA")
print("="*80)

try:
    print(f"Cargando desde: {TEST_IMAGE_PATH}")
    img = cv2.imread(TEST_IMAGE_PATH)
    if img is None:
        raise ValueError("No se pudo cargar la imagen")

    h, w = img.shape[:2]
    print(f"✅ Imagen cargada exitosamente")
    print(f"   Tamaño: {w}x{h}")
    print(f"   Shape: {img.shape}")
except Exception as e:
    print(f"❌ Error cargando imagen: {e}")
    sys.exit(1)

# 3. Preprocesar imagen
print("\n" + "="*80)
print("3. PREPROCESANDO IMAGEN")
print("="*80)

try:
    # Convertir BGR a RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Detectar tamaño de entrada del modelo
    input_shape = model.input_shape
    if len(input_shape) == 4:
        target_h, target_w = input_shape[1], input_shape[2]
        print(f"Tamaño de entrada del modelo: {target_w}x{target_h}")

        # Redimensionar
        img_resized = cv2.resize(img_rgb, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img_rgb
        print("No se requiere redimensionamiento")

    # Normalizar a [0, 1]
    img_float = img_resized.astype(np.float32) / 255.0

    # Añadir dimensión de batch
    img_batch = np.expand_dims(img_float, axis=0)

    print(f"✅ Imagen preprocesada")
    print(f"   Shape del batch: {img_batch.shape}")
except Exception as e:
    print(f"❌ Error preprocesando: {e}")
    sys.exit(1)

# 4. Ejecutar inferencia
print("\n" + "="*80)
print("4. EJECUTANDO INFERENCIA")
print("="*80)

try:
    print("Ejecutando predicción...")
    prediction = model.predict(img_batch, verbose=0)

    print(f"✅ Inferencia completada")
    print(f"   Shape de salida: {prediction.shape}")
    print(f"   Min value: {prediction.min():.4f}")
    print(f"   Max value: {prediction.max():.4f}")
    print(f"   Mean value: {prediction.mean():.4f}")
except Exception as e:
    print(f"❌ Error en inferencia: {e}")
    sys.exit(1)

# 5. Procesar máscara
print("\n" + "="*80)
print("5. PROCESANDO MÁSCARA")
print("="*80)

try:
    # Extraer máscara
    mask = prediction[0]

    # Detectar número de canales
    if len(mask.shape) == 3:
        n_channels = mask.shape[2]
        print(f"Número de canales: {n_channels}")

        if n_channels == 1:
            mask_single = mask.squeeze()
        else:
            # Usar argmax para multiclase
            mask_single = np.argmax(mask, axis=-1)
            if mask_single.max() > 0:
                mask_single = mask_single / mask_single.max()
    else:
        mask_single = mask

    print(f"Máscara procesada shape: {mask_single.shape}")

    # Aplicar umbral
    mask_binary = (mask_single > 0.5).astype(np.uint8)

    # Redimensionar a tamaño original
    mask_resized = cv2.resize(mask_binary, (w, h), interpolation=cv2.INTER_NEAREST)

    # Convertir a 0-255
    mask_final = (mask_resized * 255).astype(np.uint8)

    print(f"✅ Máscara procesada")
    print(f"   Shape final: {mask_final.shape}")
    print(f"   Píxeles positivos: {np.sum(mask_final > 0)}")
    print(f"   Porcentaje de área: {(np.sum(mask_final > 0) / (h * w)) * 100:.2f}%")
except Exception as e:
    print(f"❌ Error procesando máscara: {e}")
    sys.exit(1)

# 6. Calcular bounding box
print("\n" + "="*80)
print("6. CALCULANDO BOUNDING BOX")
print("="*80)

try:
    coords = np.column_stack(np.where(mask_final > 0))

    if len(coords) == 0:
        print("⚠️  Máscara vacía - no se detectó ningún objeto")
    else:
        ymin, xmin = coords.min(axis=0)
        ymax, xmax = coords.max(axis=0)

        bbox_w = xmax - xmin + 1
        bbox_h = ymax - ymin + 1

        print(f"✅ Bounding box calculado")
        print(f"   Coordenadas: ({xmin}, {ymin}) -> ({xmax}, {ymax})")
        print(f"   Tamaño: {bbox_w}x{bbox_h}")
        print(f"   Área del bbox: {bbox_w * bbox_h} px²")
except Exception as e:
    print(f"❌ Error calculando bbox: {e}")
    sys.exit(1)

# 7. Guardar visualización
print("\n" + "="*80)
print("7. GUARDANDO VISUALIZACIÓN")
print("="*80)

try:
    output_dir = "/home/carlos/Documents/croper_Opencv"

    # Crear overlay
    overlay = img.copy()
    color_mask = np.zeros_like(img)
    color_mask[:, :, 1] = mask_final  # Verde
    cv2.addWeighted(color_mask, 0.5, overlay, 1.0, 0, overlay)

    # Dibujar bbox si existe
    if len(coords) > 0:
        cv2.rectangle(overlay, (xmin, ymin), (xmax, ymax), (0, 255, 255), 2)

        # Recortar y guardar
        crop = img[ymin:ymax+1, xmin:xmax+1]
        crop_path = os.path.join(output_dir, "test_crop.jpg")
        cv2.imwrite(crop_path, crop)
        print(f"✅ Crop guardado: {crop_path}")

    # Guardar overlay
    overlay_path = os.path.join(output_dir, "test_overlay.jpg")
    cv2.imwrite(overlay_path, overlay)
    print(f"✅ Overlay guardado: {overlay_path}")

    # Guardar máscara
    mask_path = os.path.join(output_dir, "test_mask.jpg")
    cv2.imwrite(mask_path, mask_final)
    print(f"✅ Máscara guardada: {mask_path}")

except Exception as e:
    print(f"❌ Error guardando visualización: {e}")
    sys.exit(1)

# Resumen final
print("\n" + "="*80)
print("RESUMEN")
print("="*80)
print("✅ Todas las pruebas pasaron exitosamente")
print()
print("El modelo está listo para usar en el notebook.")
print("Puedes proceder a ejecutar el pipeline completo.")
print("="*80)
