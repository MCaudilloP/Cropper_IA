import os
from pathlib import Path

def save_model_with_score(model, history, base_path=None,
                         metric="accuracy", prefix="transunet", n_classes=2):
    # Si no se proporciona base_path, usar DATA_ROOT/weights
    if base_path is None:
        from config import DATA_ROOT
        base_path = str(DATA_ROOT / "weights")
    """
    Guarda el modelo con un nombre basado en el score de una métrica específica.

    Args:
        model: Modelo de Keras a guardar
        history: Objeto History de Keras con las métricas del entrenamiento
        base_path: Directorio base donde guardar el modelo
        metric: Métrica a usar para el score (default: "accuracy")
        prefix: Prefijo para el nombre del archivo (default: "transunet")
        n_classes: Número de clases para incluir en nombre (default: 2)

    Returns:
        str: Ruta completa del archivo guardado
    """

    # Obtener el score de la métrica especificada
    score_value = history.history[metric][-1]  # Tomar el último valor de la métrica

    # Convertir a string y extraer 4 dígitos (ej: 0.9811 -> "9811")
    score_int = int(score_value * 10000)
    score_str = str(score_int).zfill(4)

    print(f"📊 Score ({metric}): {score_value:.4f} ({score_str})")

    # Crear el directorio si no existe
    os.makedirs(base_path, exist_ok=True)

    # Construir la ruta completa
    filename = f"{prefix}_{score_str}.keras" if n_classes == 2 else f"{prefix}_{score_str}_{n_classes}.keras"
    full_path = os.path.join(base_path, filename)

    print(f"💾 Guardando modelo: {filename}")

    try:
        # Guardado directo en formato Keras
        model.save(full_path, include_optimizer=False)

        print(f"✅ Modelo guardado en: {full_path}")
        return full_path

    except Exception as e:
        print(f"❌ Error guardando modelo: {e}")
        raise
