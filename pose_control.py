#!/usr/bin/env python3
"""Nodo ROS 2 para deteccion de gestos con MediaPipe Pose Landmarker.

Publica:
  /pose_control (std_msgs/Bool): True = detector de movimiento habilitado.
                                False = detector de movimiento deshabilitado.

  /action_pose  (std_msgs/String): nombre de una pose de movimiento reconocida.

Las poses de activacion y las poses de movimiento son independientes.
Las poses de movimiento se agregan en EVALUADORES_POSES_ACCION (ADELANTE, RETROCEDE, DETENTE, GIRO_DERECHA, GIRO_IZQUIERDA y SIGUEME)

La pose activadora se selecciona modificando POSE_ACTIVADORA:
  1 = pose T original
  2 = pose de saludo: brazo derecho en forma de L, con el segmento
      hombro-codo horizontal y el segmento codo-muneca vertical.
"""

import time
from dataclasses import dataclass
from collections import deque
from pathlib import Path
import math
import signal
import shutil
import struct
import subprocess
import tempfile
import wave

import cv2
import mediapipe as mp
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from std_msgs.msg import Bool, String
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =====================================================
# 1. CONFIGURACION GENERAL Y TIEMPOS
# =====================================================

ruta_raiz = Path(__file__).resolve().parent.parent

#RUTA_MODELO = str(ruta_raiz / "mediapipe_models" / "pose_landmarker_lite.task")
RUTA_MODELO = str(ruta_raiz / "mediapipe_models" / "pose_landmarker_full.task")
#RUTA_MODELO = str(ruta_raiz / "mediapipe_models" / "pose_landmarker_heavy.task")
ID_CAMARA = 0

# Imagen del easter egg OMG. Coloca el archivo en esta ruta o modifica esta
# variable para apuntar a cualquier otra ubicacion.
RUTA_IMAGEN_OMG = ruta_raiz / "docs" / "ohmygad.jpg"

# Pose que controla el inicio/pausa del escaneo:
# 1 = Pose T original
# 2 = Pose de saludo: brazo derecho en forma de L.
POSE_ACTIVADORA = 2

# Geometria de la pose activadora 2. Los angulos se miden en la imagen:
# el brazo superior debe estar cerca de la horizontal y el antebrazo cerca
# de la vertical, permitiendo hasta 30 grados de inclinacion hacia dentro.
POSE2_BRAZO_SUPERIOR_ANGULO_HORIZONTAL_MAX = 30.0
POSE2_ANTEBRAZO_ANGULO_HACIA_DENTRO_MIN = -10.0
POSE2_ANTEBRAZO_ANGULO_HACIA_DENTRO_MAX = 30.0
POSE2_ANTEBRAZO_ELEVACION_MIN = 0.30
# El brazo anatomico izquierdo (lado derecho de la imagen espejada) debe
# permanecer extendido hacia abajo y junto al costado.
POSE2_CODO_REPOSO_DEBAJO_HOMBRO_MIN = 0.25
POSE2_MUNECA_REPOSO_DEBAJO_CODO_MIN = 0.25
POSE2_DESVIACION_BRAZO_REPOSO_MAX = 0.45
POSE2_ANGULO_CODO_REPOSO_MIN = 135.0

TIEMPO_MANTENER_POSE_ACTIVADORA = 2.0
TOLERANCIA_PERDIDA_POSE = 0.4
TOLERANCIA_LIBERACION_POSE = 0.4
VISIBILIDAD_MINIMA_PUNTOS = 0.50
TAMANO_HISTORIAL_ANGULOS = 100

# Confirmacion temporal individual para cada pose de movimiento.
# Cada gesto debe mantenerse su propio tiempo antes de publicarse en /action_pose.
# DETENTE tiene un tiempo corto para priorizar la orden de parada.
# Ajusta estos valores sin modificar la geometria de los evaluadores.
TIEMPOS_CONFIRMACION_POSES = {
    "ADELANTE": 1.00,
    "SIGUEME": 1.00,
    "DETENTE": 0.25,
    "GIRO_DERECHA": 1.00,
    "GIRO_IZQUIERDA": 1.00,
    "RETROCEDE": 1.00,
}
# Tolerancia comun para perdidas breves de deteccion de cualquier pose.
TOLERANCIA_PERDIDA_POSE_ACCION = 0.30

# -----------------------------------------------------
# 2.1. UMBRALES DE ADELANTE
# -----------------------------------------------------
# Umbrales geometricos simplificados de ADELANTE.
# Solo se evalua: hombros nivelados, muñecas aproximadamente a la altura
# de sus hombros y ligeramente hacia fuera, y antebrazos casi verticales.
# Las distancias se normalizan por la anchura entre hombros.
ADELANTE_NIVEL_HOMBROS_MAX = 0.18
ADELANTE_MUNECA_HACIA_FUERA_MIN = 0.05
ADELANTE_MUNECA_HACIA_FUERA_MAX = 0.55
ADELANTE_TOLERANCIA_ALTURA_MUNECA = 0.30
ADELANTE_DIFERENCIA_ALTURA_MUNECAS_MAX = 0.20
# Para el antebrazo ya no imponemos una elevacion maxima: en la referencia
# las muñecas pueden quedar bastante por encima de los codos.
ADELANTE_ELEVACION_ANTEBRAZO_MIN = 0.02
ADELANTE_ANGULO_VERTICAL_ANTEBRAZO_MAX = 40.0

# -----------------------------------------------------
# 2.2. UMBRALES DE DETENTE
# -----------------------------------------------------
# Umbrales geometricos de DETENTE (brazos cruzados a la altura del pecho).
# Las distancias se normalizan por la anchura horizontal entre hombros.
DETENTE_NIVEL_HOMBROS_MAX = 0.18
DETENTE_CODO_HACIA_FUERA_MIN = 0.02
DETENTE_CODO_HACIA_FUERA_MAX = 0.32
DETENTE_MUNECA_HACIA_DENTRO_MIN = 0.12
DETENTE_MUNECA_HACIA_DENTRO_MAX = 0.75
DETENTE_MUNECA_DEBAJO_HOMBRO_MIN = 0.10
DETENTE_MUNECA_DEBAJO_HOMBRO_MAX = 0.80
DETENTE_DIFERENCIA_ALTURA_MUNECAS_MAX = 0.20
# True exige que los dos segmentos codo-muneca se crucen formando una X.
DETENTE_EXIGIR_BRAZOS_CRUZADOS = True
# Tolerancia de extension de los segmentos, expresada como fraccion de longitud.
DETENTE_TOLERANCIA_CRUCE_SEGMENTOS = 0.04

# -----------------------------------------------------
# 2.3. UMBRALES DE GIROS
# -----------------------------------------------------
# Umbrales geometricos de GIRO_DERECHA.
# La mano derecha anatomica aparece a la izquierda de la imagen espejada.
# Se usa RIGHT (12,14,16) para el brazo activo y LEFT (11,13,15) para
# el brazo que permanece abajo junto al costado.
# Todas las distancias se normalizan por la anchura entre hombros.
GIRO_NIVEL_HOMBROS_MAX = 0.20
GIRO_CODO_ACTIVO_HACIA_FUERA_MIN = 0.45
GIRO_CODO_ACTIVO_HACIA_FUERA_MAX = 1.10
GIRO_CODO_ACTIVO_DEBAJO_HOMBRO_MIN = 0.15
GIRO_CODO_ACTIVO_DEBAJO_HOMBRO_MAX = 0.75
GIRO_ANGULO_CODO_ACTIVO_MIN = 55.0
GIRO_ANGULO_CODO_ACTIVO_MAX = 130.0
GIRO_ANTEBRAZO_HACIA_DENTRO_MIN = 0.50
GIRO_ANTEBRAZO_HACIA_DENTRO_MAX = 1.40
GIRO_ANGULO_HORIZONTAL_ANTEBRAZO_MAX = 35.0
GIRO_DESVIACION_MUNECA_CENTRO_MAX = 0.40
GIRO_MUNECA_DEBAJO_HOMBROS_MIN = 0.10
GIRO_MUNECA_DEBAJO_HOMBROS_MAX = 0.75
GIRO_CODO_REPOSO_DEBAJO_HOMBRO_MIN = 0.25
GIRO_MUNECA_REPOSO_DEBAJO_CODO_MIN = 0.25
GIRO_DESVIACION_BRAZO_REPOSO_MAX = 0.45
GIRO_ANGULO_CODO_REPOSO_MIN = 135.0

# -----------------------------------------------------
# 2.4. UMBRALES DE SIGUEME
# -----------------------------------------------------
# Umbrales geometricos de SIGUEME: ambos brazos levantados sobre la cabeza.
# Solo se usan hombros, codos, munecas y puntos faciales de Pose Landmarker.
# Las distancias se normalizan por la anchura horizontal entre hombros.
SIGUEME_NIVEL_HOMBROS_MAX = 0.18
SIGUEME_ANGULO_HORIZONTAL_BRAZO_SUPERIOR_MAX = 15.0
SIGUEME_DESVIACION_LINEA_CODOS_MAX = 0.18
SIGUEME_CODO_HACIA_FUERA_MIN = 0.20
SIGUEME_MUNECA_SOBRE_CARA_MIN = 0.02
SIGUEME_ELEVACION_ANTEBRAZO_MIN = 0.25
# Angulo firmado: negativo = ligera inclinacion hacia fuera, positivo = hacia dentro.
SIGUEME_ANGULO_ANTEBRAZO_HACIA_DENTRO_MIN = -5.0
SIGUEME_ANGULO_ANTEBRAZO_HACIA_DENTRO_MAX = 20.0
SIGUEME_VISIBILIDAD_CARA_MIN = 0.35

# -----------------------------------------------------
# 2.5. UMBRALES DE OMG (EASTER EGG VISUAL)
# -----------------------------------------------------
# OMG se reconoce por dos triangulos hombro-codo-muneca, uno por brazo.
# El codo forma el vertice exterior; la muneca vuelve hacia el centro y queda
# por encima del hombro. Los dos triangulos deben ser aproximadamente isosceles
# y simetricos. Las distancias se normalizan por la anchura entre hombros.
OMG_VISIBILIDAD_BRAZOS_MIN = 0.35
OMG_CODO_HACIA_FUERA_MIN = SIGUEME_CODO_HACIA_FUERA_MIN
OMG_MUNECA_HACIA_CENTRO_MIN = 0.05
OMG_CODO_SOBRE_HOMBRO_MIN = 0.02
OMG_MUNECA_SOBRE_HOMBRO_MIN = 0.10
OMG_MUNECA_SOBRE_CODO_MIN = 0.02
OMG_ALTURA_TRIANGULO_MIN = 0.10
OMG_RELACION_LADOS_TRIANGULO_MAX = 1.80
OMG_SIMETRIA_TRIANGULOS_MAX = 0.55
OMG_SIMETRIA_ALTURA_CODOS_MAX = 0.25
OMG_SIMETRIA_ALTURA_MUNECAS_MAX = 0.35
OMG_MUNECA_DESVIACION_CENTRO_MAX = 0.45
OMG_SEPARACION_MUNECAS_MIN = 0.08
OMG_SEPARACION_MUNECAS_MAX = 0.65
OMG_VISIBILIDAD_CARA_MIN = SIGUEME_VISIBILIDAD_CARA_MIN
OMG_TIEMPO_CONFIRMACION = 0.30
OMG_TOLERANCIA_PERDIDA = 0.30
OMG_ESCALA_IMAGEN_CARA = 5.00

# -----------------------------------------------------
# 2.6. UMBRALES DE RETROCEDE
# -----------------------------------------------------
# Umbrales geometricos de RETROCEDE: ambos codos salen hacia los lados y
# ambos antebrazos apuntan hacia el pecho. Las munecas quedan separadas,
# cada una a un lado del centro del torso. Distancias normalizadas por la
# anchura entre hombros.
RETROCEDE_NIVEL_HOMBROS_MAX = 0.20
RETROCEDE_CODO_HACIA_FUERA_MIN = 0.20
RETROCEDE_CODO_HACIA_FUERA_MAX = 0.90
RETROCEDE_CODO_DEBAJO_HOMBRO_MIN = 0.05
RETROCEDE_CODO_DEBAJO_HOMBRO_MAX = 0.70
RETROCEDE_ANGULO_CODO_MIN = 55.0
RETROCEDE_ANGULO_CODO_MAX = 145.0
RETROCEDE_MUNECA_HACIA_CENTRO_MIN = 0.12
RETROCEDE_MUNECA_HACIA_CENTRO_MAX = 0.75
RETROCEDE_ANTEBRAZO_HORIZONTAL_MAX = 50.0
RETROCEDE_MUNECA_PECHO_MIN = 0.10
RETROCEDE_MUNECA_PECHO_MAX = 0.80
RETROCEDE_SEPARACION_MUNECAS_MIN = 0.12
RETROCEDE_SEPARACION_MUNECAS_MAX = 0.65
RETROCEDE_EXIGIR_MUNECAS_EN_LADOS_OPUESTOS = True

# =====================================================
# 3. CONFIGURACION DE SONIDOS Y NOTIFICACIONES
# =====================================================

# Avisos al habilitar/deshabilitar el detector.
# Los sonidos WAV se generan con la biblioteca estandar de Python; no se
# necesita instalar un paquete de sonidos. Se usa pw-play y, como alternativa,
# aplay. Las notificaciones de escritorio son opcionales: solo se muestran si
# notify-send ya esta disponible en el sistema.
SONIDO_HABILITADO = True
NOTIFICACIONES_ESCRITORIO_HABILITADAS = True
DIRECTORIO_SONIDOS = Path(tempfile.gettempdir()) / "pose_control_sounds"
SONIDO_ACTIVACION = DIRECTORIO_SONIDOS / "activation.wav"
SONIDO_DESACTIVACION = DIRECTORIO_SONIDOS / "deactivation.wav"
# Las poses de movimiento usan SONIDO_ACTIVACION, excepto la pose "DETENTE",
# que queda reservada para SONIDO_DESACTIVACION.


def crear_archivo_tonos(destino, frecuencias, duracion_tono=0.13, frecuencia_muestreo=44100):
    """Genera un WAV corto usando solo modulos incluidos en Python."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    muestras = []
    muestras_desvanecimiento = max(1, int(frecuencia_muestreo * 0.015))

    for frecuencia in frecuencias:
        muestras_totales = int(frecuencia_muestreo * duracion_tono)
        for indice in range(muestras_totales):
            envelope = min(1.0, indice / muestras_desvanecimiento, (muestras_totales - indice) / muestras_desvanecimiento)
            value = 0.32 * envelope * math.sin(2.0 * math.pi * frecuencia * indice / frecuencia_muestreo)
            muestras.append(struct.pack("<h", int(value * 32767)))

    with wave.open(str(destino), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(frecuencia_muestreo)
        wav_file.writeframes(b"".join(muestras))

# =====================================================
# 4. CONEXIONES DEL ESQUELETO
# =====================================================

# Conexiones entre los 33 puntos del cuerpo.
CONEXIONES_ESQUELETO = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12),
    (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),
    (11, 23), (12, 24),
    (23, 24),
    (23, 25), (25, 27),
    (27, 29), (29, 31),
    (27, 31),
    (24, 26), (26, 28),
    (28, 30), (30, 32),
    (28, 32),
]


# =====================================================
# 5. FUNCIONES AUXILIARES Y CALCULOS
# =====================================================

def dibujar_esqueleto(imagen, puntos):
    """Dibuja el esqueleto detectado sobre la imagen BGR de OpenCV."""
    alto, ancho, _ = imagen.shape
    points = []

    for punto in puntos:
        x = int(punto.x * ancho)
        y = int(punto.y * alto)
        points.append((x, y))

    for start, end in CONEXIONES_ESQUELETO:
        if (
            puntos[start].visibility > 0.5
            and puntos[end].visibility > 0.5
        ):
            cv2.line(imagen, points[start], points[end], (0, 255, 0), 2)

    for indice, point in enumerate(points):
        if puntos[indice].visibility > 0.5:
            cv2.circle(imagen, point, 5, (0, 0, 255), -1)


def calcular_angulo(punto_a, punto_b, punto_c):
    """Calcula el angulo A-B-C en grados usando coordenadas 3D."""
    a = np.array([punto_a.x, punto_a.y, punto_a.z], dtype=float)
    b = np.array([punto_b.x, punto_b.y, punto_b.z], dtype=float)
    c = np.array([punto_c.x, punto_c.y, punto_c.z], dtype=float)

    vector_1 = a - b
    vector_2 = c - b

    magnitude_1 = np.linalg.norm(vector_1)
    magnitude_2 = np.linalg.norm(vector_2)

    if magnitude_1 == 0.0 or magnitude_2 == 0.0:
        return None

    cosine_angle = np.dot(vector_1, vector_2) / (magnitude_1 * magnitude_2)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine_angle)))


def imprimir_puntos_corporales(puntos, forma_imagen):
    alto, ancho, _ = forma_imagen
    joints = {
        "HOMBRO_IZQ": 11,
        "HOMBRO_DER": 12,
        "CODO_IZQ": 13,
        "CODO_DER": 14,
        "MUNECA_IZQ": 15,
        "MUNECA_DER": 16,
        "LEFT_HIP": 23,
        "RIGHT_HIP": 24,
    }

    print("\n========== LANDMARKS ==========")
    for name, indice in joints.items():
        punto = puntos[indice]
        x, y, z = punto.x, punto.y, punto.z
        pixel_x = int(x * ancho)
        pixel_y = int(y * alto)

        print(f"\n{name} (Index {indice})")
        print(f"  Normalized: ({x:.3f}, {y:.3f}, {z:.3f})")
        print(f"  Pixel: ({pixel_x}, {pixel_y})")
        print(f"  Visibility: {punto.visibility:.3f}")
    print("===============================")


def imprimir_angulos_brazos(puntos_mundo):
    angulo_izq = calcular_angulo(
        puntos_mundo[11], puntos_mundo[13], puntos_mundo[15]
    )
    angulo_der = calcular_angulo(
        puntos_mundo[12], puntos_mundo[14], puntos_mundo[16]
    )

    print("\n========== ANGULOS ARTICULARES ==========")
    if angulo_izq is not None:
        print(f"Angulo codo izquierdo: {angulo_izq:.2f} grados")
    if angulo_der is not None:
        print(f"Angulo codo derecho:   {angulo_der:.2f} grados")
    print("=========================================")


def obtener_posicion_muneca(puntos_mundo, lado="derecha"):
    if lado == "derecha":
        shoulder = puntos_mundo[12]
        wrist = puntos_mundo[16]
    elif lado == "izquierda":
        shoulder = puntos_mundo[11]
        wrist = puntos_mundo[15]
    else:
        return None

    return np.array([
        wrist.x - shoulder.x,
        wrist.y - shoulder.y,
        wrist.z - shoulder.z,
    ])


def puntos_visibles(puntos, indices):
    return all(
        puntos[indice].visibility >= VISIBILIDAD_MINIMA_PUNTOS
        for indice in indices
    )


def posicion_en_pixeles(punto, forma_imagen):
    alto, ancho = forma_imagen[:2]
    return np.array([
        punto.x * ancho,
        punto.y * alto,
    ], dtype=float)


# Las poses activadoras se evalúan por separado de los gestos de movimiento.
# Solo se utilizan hombros, codos y muñecas; no se exige detectar cintura ni piernas.

# -----------------------------------------------------
# 5.1. POSE ACTIVADORA 1: POSE T
# -----------------------------------------------------
def es_pose_activadora_1(puntos, puntos_mundo, forma_imagen):
    """Pose 1: ambos brazos extendidos lateralmente (pose T)."""
    required = [11, 12, 13, 14, 15, 16]
    if not puntos_visibles(puntos, required):
        return False

    hombro_izq = posicion_en_pixeles(puntos[11], forma_imagen)
    hombro_der = posicion_en_pixeles(puntos[12], forma_imagen)
    codo_izq = posicion_en_pixeles(puntos[13], forma_imagen)
    codo_der = posicion_en_pixeles(puntos[14], forma_imagen)
    muneca_izq = posicion_en_pixeles(puntos[15], forma_imagen)
    muneca_der = posicion_en_pixeles(puntos[16], forma_imagen)

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20:
        return False

    angulo_izq = calcular_angulo(
        puntos_mundo[11], puntos_mundo[13], puntos_mundo[15]
    )
    angulo_der = calcular_angulo(
        puntos_mundo[12], puntos_mundo[14], puntos_mundo[16]
    )

    if angulo_izq is None or angulo_der is None:
        return False
    if angulo_izq < 150 or angulo_der < 150:
        return False

    tolerance = max(12.0, anchura_hombros * 0.30)

    left_horizontal = (
        abs(codo_izq[1] - hombro_izq[1]) < tolerance
        and abs(muneca_izq[1] - hombro_izq[1]) < tolerance
    )
    right_horizontal = (
        abs(codo_der[1] - hombro_der[1]) < tolerance
        and abs(muneca_der[1] - hombro_der[1]) < tolerance
    )

    if not left_horizontal or not right_horizontal:
        return False

    left_extension = abs(muneca_izq[0] - hombro_izq[0])
    right_extension = abs(muneca_der[0] - hombro_der[0])

    if left_extension < anchura_hombros * 0.90:
        return False
    if right_extension < anchura_hombros * 0.90:
        return False

    left_direction = muneca_izq[0] - hombro_izq[0]
    right_direction = muneca_der[0] - hombro_der[0]

    if left_direction * right_direction >= 0:
        return False

    return True


# -----------------------------------------------------
# 5.2. POSE ACTIVADORA 2: SALUDO
# -----------------------------------------------------
def evaluar_pose_activadora_2(puntos, puntos_mundo, forma_imagen):
    """Evalua la pose inicial usando principalmente el brazo anatomico derecho.

    La persona debe estar orientada hacia la camara. El brazo derecho (RIGHT,
    indices 12, 14 y 16; lado izquierdo de la imagen espejada) forma una L:
    hombro-codo aproximadamente horizontal y codo-muneca ascendente, casi
    vertical, con una inclinacion de hasta 30 grados hacia dentro. El brazo
    izquierdo (LEFT, indices 11, 13 y 15) debe permanecer extendido hacia abajo
    y junto al costado para distinguir esta pose de SIGUEME.

    Retorna (detectada, diagnostico) para facilitar el ajuste en camara.
    """
    # Se necesitan ambos hombros y los dos brazos: el derecho realiza el
    # saludo y el izquierdo debe permanecer en reposo junto al costado.
    required = [11, 12, 13, 14, 15, 16]
    if not puntos_visibles(puntos, required):
        return False, "faltan hombros, codos o munecas de ambos brazos"

    points = {
        indice: posicion_en_pixeles(puntos[indice], forma_imagen)
        for indice in required
    }
    hombro_izq = points[11]
    hombro_der = points[12]
    codo_izq = points[13]
    codo_der = points[14]
    muneca_izq = points[15]
    muneca_der = points[16]

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20:
        return False, "persona demasiado lejos o de perfil"

    # 1. Hombros nivelados: evita evaluar una postura claramente inclinada.
    error_nivel_hombros = abs(hombro_izq[1] - hombro_der[1])
    if error_nivel_hombros > anchura_hombros * 0.18:
        return False, "hombros desnivelados"

    # 2. Comprobar que el torso este orientado hacia la camara. Se conserva
    # este filtro, pero ya no se exigen posicion de la cabeza ni del otro brazo.
    shoulder_vector_3d = np.array([
        puntos_mundo[11].x - puntos_mundo[12].x,
        puntos_mundo[11].y - puntos_mundo[12].y,
        puntos_mundo[11].z - puntos_mundo[12].z,
    ], dtype=float)
    shoulder_span_3d = np.linalg.norm(shoulder_vector_3d)
    if shoulder_span_3d < 1e-6:
        return False, "no se puede estimar orientacion del torso"

    horizontal_ratio = abs(shoulder_vector_3d[0]) / shoulder_span_3d
    depth_ratio = abs(shoulder_vector_3d[2]) / shoulder_span_3d
    if horizontal_ratio < 0.75 or depth_ratio > 0.55:
        return False, "orienta el torso hacia la camara"

    # Direccion hacia el lado anatomico derecho de la persona. Esto permite
    # que la comprobacion funcione tanto con imagen espejada como sin espejar.
    centro_hombros = (hombro_izq + hombro_der) / 2.0
    signo_lateral_der = np.sign(hombro_der[0] - centro_hombros[0])
    if signo_lateral_der == 0:
        return False, "no se distingue el lado derecho del cuerpo"

    # 3. BRAZO SUPERIOR: hombro-codo extendido hacia fuera y casi horizontal.
    # La desviacion angular maxima se mide respecto a la horizontal.
    right_elbow_outward = (codo_der[0] - hombro_der[0]) * signo_lateral_der
    right_elbow_drop = codo_der[1] - hombro_der[1]
    if not (anchura_hombros * 0.18 <= right_elbow_outward <= anchura_hombros * 0.80):
        return False, "codo derecho no esta extendido hacia fuera"

    upper_arm_angle = np.degrees(
        np.arctan2(abs(right_elbow_drop), max(right_elbow_outward, 1e-6))
    )
    if upper_arm_angle > POSE2_BRAZO_SUPERIOR_ANGULO_HORIZONTAL_MAX:
        return False, (
            f"brazo hombro-codo inclinado {upper_arm_angle:.0f} grados "
            f"(max {POSE2_BRAZO_SUPERIOR_ANGULO_HORIZONTAL_MAX:.0f})"
        )

    # 4. ANTEBRAZO: la muneca debe quedar por encima del codo. El angulo se
    # calcula desde la vertical; positivo significa inclinacion hacia dentro,
    # es decir, en direccion al centro del cuerpo/cabeza.
    right_forearm_rise = codo_der[1] - muneca_der[1]
    if right_forearm_rise < anchura_hombros * POSE2_ANTEBRAZO_ELEVACION_MIN:
        return False, "muneca derecha no esta suficientemente por encima del codo"

    right_forearm_inward = (muneca_der[0] - codo_der[0]) * (-signo_lateral_der)
    forearm_angle_inward = np.degrees(
        np.arctan2(right_forearm_inward, max(right_forearm_rise, 1e-6))
    )
    if not (
        POSE2_ANTEBRAZO_ANGULO_HACIA_DENTRO_MIN
        <= forearm_angle_inward
        <= POSE2_ANTEBRAZO_ANGULO_HACIA_DENTRO_MAX
    ):
        return False, (
            f"antebrazo inclinado {forearm_angle_inward:.0f} grados hacia dentro "
            f"(rango {POSE2_ANTEBRAZO_ANGULO_HACIA_DENTRO_MIN:.0f} a "
            f"{POSE2_ANTEBRAZO_ANGULO_HACIA_DENTRO_MAX:.0f})"
        )

    # 5. BRAZO IZQUIERDO EN REPOSO: debe colgar junto al costado, con el
    # codo debajo del hombro, la muneca debajo del codo y el codo extendido.
    # Las distancias se normalizan por la anchura entre hombros.
    descenso_codo_reposo = (codo_izq[1] - hombro_izq[1]) / anchura_hombros
    if descenso_codo_reposo < POSE2_CODO_REPOSO_DEBAJO_HOMBRO_MIN:
        return False, (
            f"brazo izquierdo no esta en reposo: codo debajo del hombro "
            f"{descenso_codo_reposo:.2f}x / minimo "
            f"{POSE2_CODO_REPOSO_DEBAJO_HOMBRO_MIN:.2f}x"
        )

    descenso_muneca_reposo = (muneca_izq[1] - codo_izq[1]) / anchura_hombros
    if descenso_muneca_reposo < POSE2_MUNECA_REPOSO_DEBAJO_CODO_MIN:
        return False, (
            f"brazo izquierdo no esta en reposo: muneca debajo del codo "
            f"{descenso_muneca_reposo:.2f}x / minimo "
            f"{POSE2_MUNECA_REPOSO_DEBAJO_CODO_MIN:.2f}x"
        )

    desviacion_codo_reposo = abs(codo_izq[0] - hombro_izq[0]) / anchura_hombros
    desviacion_muneca_reposo = abs(muneca_izq[0] - hombro_izq[0]) / anchura_hombros
    if (
        desviacion_codo_reposo > POSE2_DESVIACION_BRAZO_REPOSO_MAX
        or desviacion_muneca_reposo > POSE2_DESVIACION_BRAZO_REPOSO_MAX
    ):
        return False, (
            f"brazo izquierdo separado del costado: codo {desviacion_codo_reposo:.2f}x, "
            f"muneca {desviacion_muneca_reposo:.2f}x / maximo "
            f"{POSE2_DESVIACION_BRAZO_REPOSO_MAX:.2f}x"
        )

    angulo_codo_reposo = calcular_angulo(
        puntos_mundo[11], puntos_mundo[13], puntos_mundo[15]
    )
    if (
        angulo_codo_reposo is None
        or angulo_codo_reposo < POSE2_ANGULO_CODO_REPOSO_MIN
    ):
        texto_angulo = (
            f"{angulo_codo_reposo:.0f} grados" if angulo_codo_reposo is not None
            else "no disponible"
        )
        return False, (
            f"brazo izquierdo debe permanecer extendido: angulo del codo "
            f"{texto_angulo} / minimo {POSE2_ANGULO_CODO_REPOSO_MIN:.0f} grados"
        )

    return True, (
        "reconocida: brazo derecho en L y brazo izquierdo extendido en reposo"
    )


def es_pose_activadora_2(puntos, puntos_mundo, forma_imagen):
    """Devuelve True solo para el saludo con el brazo anatomico derecho."""
    detectada, _ = evaluar_pose_activadora_2(puntos, puntos_mundo, forma_imagen)
    return detectada

def es_pose_activadora(puntos, puntos_mundo, forma_imagen):
    if POSE_ACTIVADORA == 1:
        return es_pose_activadora_1(puntos, puntos_mundo, forma_imagen)
    if POSE_ACTIVADORA == 2:
        return es_pose_activadora_2(puntos, puntos_mundo, forma_imagen)
    raise ValueError("POSE_ACTIVADORA debe ser 1 o 2.")


# =====================================================
# 6. EVALUADORES DE POSES DE MOVIMIENTO
# =====================================================

@dataclass
class EvaluacionPose:
    """Resultado comun de evaluacion para cualquier pose de movimiento.

    comentarios contiene pares (cumple_criterio, comentario). Esta estructura
    permite que cada nuevo gesto aporte sus propios comentarios sin modificar
    la interfaz ni la maquina de estados ROS.
    """
    nombre: str
    detectada: bool
    comentarios: list

    @property
    def criterios_cumplidos(self):
        return sum(1 for ok, _ in self.comentarios if ok)

    @property
    def total_criterios(self):
        return len(self.comentarios)

    @property
    def puntuacion(self):
        return self.criterios_cumplidos / self.total_criterios if self.total_criterios else 0.0


# -----------------------------------------------------
# 6.1. ADELANTE
# -----------------------------------------------------
def evaluar_pose_adelante(puntos, puntos_mundo, forma_imagen):
    """Evalua ADELANTE sin restringir innecesariamente la altura de los codos.

    Criterios:
      1) hombros aproximadamente nivelados;
      2) cada muñeca cerca de la altura de su hombro y ligeramente hacia fuera;
      3) cada muñeca por encima de su codo;
      4) la linea codo-muñeca relativamente vertical.

    Las distancias se normalizan por la anchura horizontal de hombros.
    No se usa una elevacion maxima del antebrazo: la imagen de referencia
    muestra una separacion vertical considerable entre codo y muñeca.
    """
    comentarios = []
    required = [11, 12, 13, 14, 15, 16]

    if not puntos_visibles(puntos, required):
        return EvaluacionPose(
            "ADELANTE", False,
            [(False, "Muestra ambos hombros, codos y muñecas a la camara.")]
        )

    points = {
        indice: posicion_en_pixeles(puntos[indice], forma_imagen)
        for indice in required
    }
    hombro_izq, hombro_der = points[11], points[12]
    codo_izq, codo_der = points[13], points[14]
    muneca_izq, muneca_der = points[15], points[16]

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20:
        return EvaluacionPose(
            "ADELANTE", False,
            [(False, "Encuadra el torso; la anchura entre hombros es demasiado pequeña.")]
        )

    nivel_hombros = abs(hombro_izq[1] - hombro_der[1]) / anchura_hombros
    comentarios.append((
        nivel_hombros <= ADELANTE_NIVEL_HOMBROS_MAX,
        f"Hombros nivelados: {nivel_hombros:.2f}x / max {ADELANTE_NIVEL_HOMBROS_MAX:.2f}x."
    ))

    centro_hombros_x = (hombro_izq[0] + hombro_der[0]) / 2.0
    signo_izq = float(np.sign(hombro_izq[0] - centro_hombros_x))
    signo_der = float(np.sign(hombro_der[0] - centro_hombros_x))

    if signo_izq == 0 or signo_der == 0:
        return EvaluacionPose(
            "ADELANTE", False,
            comentarios + [(False, "No se pueden distinguir los lados del cuerpo.")]
        )

    alturas_munecas = []

    for etiqueta, shoulder, elbow, wrist, outward_sign in (
        ("IZQ", hombro_izq, codo_izq, muneca_izq, signo_izq),
        ("DER", hombro_der, codo_der, muneca_der, signo_der),
    ):
        # Posicion horizontal de la muñeca con signo positivo hacia fuera.
        muneca_hacia_fuera = ((wrist[0] - shoulder[0]) * outward_sign) / anchura_hombros
        # OpenCV: Y aumenta hacia abajo; positivo significa muñeca mas baja.
        altura_muneca = (wrist[1] - shoulder[1]) / anchura_hombros
        alturas_munecas.append(wrist[1])

        # Vector del codo a la muñeca, expresado en anchuras de hombros.
        desviacion_horizontal_antebrazo = abs(wrist[0] - elbow[0]) / anchura_hombros
        elevacion_antebrazo = (elbow[1] - wrist[1]) / anchura_hombros

        # Angulo respecto a la vertical. El signo de elevacion_antebrazo importa:
        # una muñeca debajo del codo produce un angulo mayor a 90 grados.
        angulo_antebrazo = math.degrees(
            math.atan2(desviacion_horizontal_antebrazo, elevacion_antebrazo)
        )

        comentarios.extend([
            (
                ADELANTE_MUNECA_HACIA_FUERA_MIN <= muneca_hacia_fuera <= ADELANTE_MUNECA_HACIA_FUERA_MAX,
                f"{etiqueta} muñeca hacia fuera: {muneca_hacia_fuera:+.2f}x / "
                f"{ADELANTE_MUNECA_HACIA_FUERA_MIN:.2f}-{ADELANTE_MUNECA_HACIA_FUERA_MAX:.2f}x."
            ),
            (
                abs(altura_muneca) <= ADELANTE_TOLERANCIA_ALTURA_MUNECA,
                f"{etiqueta} muñeca respecto al hombro: {altura_muneca:+.2f}x / "
                f"±{ADELANTE_TOLERANCIA_ALTURA_MUNECA:.2f}x."
            ),
            (
                elevacion_antebrazo >= ADELANTE_ELEVACION_ANTEBRAZO_MIN,
                f"{etiqueta} muñeca sobre codo: elevacion {elevacion_antebrazo:+.2f}x / "
                f"minimo {ADELANTE_ELEVACION_ANTEBRAZO_MIN:.2f}x."
            ),
            (
                elevacion_antebrazo >= ADELANTE_ELEVACION_ANTEBRAZO_MIN
                and angulo_antebrazo <= ADELANTE_ANGULO_VERTICAL_ANTEBRAZO_MAX,
                f"{etiqueta} antebrazo vertical: desviacion {angulo_antebrazo:.1f}° / "
                f"max {ADELANTE_ANGULO_VERTICAL_ANTEBRAZO_MAX:.1f}°. "
                f"(desplazamiento lateral {desviacion_horizontal_antebrazo:.2f}x)"
            ),
        ])

    diferencia_nivel_munecas = abs(alturas_munecas[0] - alturas_munecas[1]) / anchura_hombros
    comentarios.append((
        diferencia_nivel_munecas <= ADELANTE_DIFERENCIA_ALTURA_MUNECAS_MAX,
        f"Muñecas a la misma altura: diferencia {diferencia_nivel_munecas:.2f}x / "
        f"max {ADELANTE_DIFERENCIA_ALTURA_MUNECAS_MAX:.2f}x."
    ))

    detectada = all(ok for ok, _ in comentarios)
    return EvaluacionPose("ADELANTE", detectada, comentarios)



def _segmentos_2d_se_intersectan(a, b, c, d, tolerancia_extension=0.04):
    """Comprueba si dos segmentos 2D se cruzan, con una pequena tolerancia."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    d = np.asarray(d, dtype=float)

    r = b - a
    s = d - c
    denominator = r[0] * s[1] - r[1] * s[0]
    offset = c - a
    numerator_t = offset[0] * s[1] - offset[1] * s[0]
    numerator_u = offset[0] * r[1] - offset[1] * r[0]

    if abs(denominator) < 1e-8:
        # Segmentos paralelos/colineales: no contamos esto como una X clara.
        return False

    t = numerator_t / denominator
    u = numerator_u / denominator
    return (
        -tolerancia_extension <= t <= 1.0 + tolerancia_extension
        and -tolerancia_extension <= u <= 1.0 + tolerancia_extension
    )


# -----------------------------------------------------
# 6.2. DETENTE
# -----------------------------------------------------
def evaluar_pose_detente(puntos, puntos_mundo, forma_imagen):
    """Evalua DETENTE: brazos cruzados delante del pecho.

    Solo utiliza hombros, codos y munecas. No requiere cintura ni piernas.
    El cruce se valida con la interseccion de ambos segmentos codo-muneca.
    """
    comentarios = []
    required = [11, 12, 13, 14, 15, 16]

    if not puntos_visibles(puntos, required):
        return EvaluacionPose(
            "DETENTE", False,
            [(False, "Muestra ambos hombros, codos y munecas a la camara.")]
        )

    points = {
        indice: posicion_en_pixeles(puntos[indice], forma_imagen)
        for indice in required
    }
    hombro_izq, hombro_der = points[11], points[12]
    codo_izq, codo_der = points[13], points[14]
    muneca_izq, muneca_der = points[15], points[16]

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20:
        return EvaluacionPose(
            "DETENTE", False,
            [(False, "Encuadra el torso; la anchura entre hombros es demasiado pequena.")]
        )

    centro_hombros_x = (hombro_izq[0] + hombro_der[0]) / 2.0
    shoulder_min_x = min(hombro_izq[0], hombro_der[0])
    shoulder_max_x = max(hombro_izq[0], hombro_der[0])

    # 1. Los hombros deben quedar aproximadamente a la misma altura.
    # Como se excluyen cintura/caderas, esto es una comprobacion de alineacion
    # superior; no pretende medir toda la inclinacion del torso.
    nivel_hombros = abs(hombro_izq[1] - hombro_der[1]) / anchura_hombros
    comentarios.append((
        nivel_hombros <= DETENTE_NIVEL_HOMBROS_MAX,
        f"Hombros nivelados: {nivel_hombros:.2f}x / max {DETENTE_NIVEL_HOMBROS_MAX:.2f}x."
    ))

    # 2. Los codos deben sobresalir ligeramente hacia el exterior de cada hombro.
    datos_brazos = (
        ("IZQ", hombro_izq, codo_izq, muneca_izq),
        ("DER", hombro_der, codo_der, muneca_der),
    )

    for etiqueta, shoulder, elbow, wrist in datos_brazos:
        side_sign = float(np.sign(shoulder[0] - centro_hombros_x))
        if side_sign == 0:
            comentarios.append((False, f"{etiqueta}: no se distingue el lado del hombro."))
            continue

        codo_hacia_fuera = ((elbow[0] - shoulder[0]) * side_sign) / anchura_hombros
        comentarios.append((
            DETENTE_CODO_HACIA_FUERA_MIN <= codo_hacia_fuera <= DETENTE_CODO_HACIA_FUERA_MAX,
            f"{etiqueta} codo hacia fuera: {codo_hacia_fuera:+.2f}x / "
            f"{DETENTE_CODO_HACIA_FUERA_MIN:.2f}-{DETENTE_CODO_HACIA_FUERA_MAX:.2f}x."
        ))

        # 3. La muneca debe desplazarse hacia el centro, quedando entre ambos hombros.
        muneca_hacia_dentro = ((shoulder[0] - wrist[0]) * side_sign) / anchura_hombros
        wrist_inside_span = (
            shoulder_min_x - anchura_hombros * 0.06
            <= wrist[0]
            <= shoulder_max_x + anchura_hombros * 0.06
        )
        comentarios.append((
            DETENTE_MUNECA_HACIA_DENTRO_MIN <= muneca_hacia_dentro <= DETENTE_MUNECA_HACIA_DENTRO_MAX
            and wrist_inside_span,
            f"{etiqueta} muneca hacia dentro: {muneca_hacia_dentro:+.2f}x / "
            f"{DETENTE_MUNECA_HACIA_DENTRO_MIN:.2f}-{DETENTE_MUNECA_HACIA_DENTRO_MAX:.2f}x; "
            f"dentro de hombros: {'si' if wrist_inside_span else 'no'}."
        ))

        # 4. La muneca queda debajo del hombro, en la zona del pecho.
        wrist_below = (wrist[1] - shoulder[1]) / anchura_hombros
        comentarios.append((
            DETENTE_MUNECA_DEBAJO_HOMBRO_MIN <= wrist_below <= DETENTE_MUNECA_DEBAJO_HOMBRO_MAX,
            f"{etiqueta} muneca debajo del hombro: {wrist_below:+.2f}x / "
            f"{DETENTE_MUNECA_DEBAJO_HOMBRO_MIN:.2f}-{DETENTE_MUNECA_DEBAJO_HOMBRO_MAX:.2f}x."
        ))

    # 5. Las dos munecas deben quedar a una altura similar.
    wrists_level = abs(muneca_izq[1] - muneca_der[1]) / anchura_hombros
    comentarios.append((
        wrists_level <= DETENTE_DIFERENCIA_ALTURA_MUNECAS_MAX,
        f"Munecas a la misma altura: diferencia {wrists_level:.2f}x / "
        f"max {DETENTE_DIFERENCIA_ALTURA_MUNECAS_MAX:.2f}x."
    ))

    # 6. Comprobar la cruz real entre los dos antebrazos.
    arms_cross = _segmentos_2d_se_intersectan(
        codo_izq,
        muneca_izq,
        codo_der,
        muneca_der,
        DETENTE_TOLERANCIA_CRUCE_SEGMENTOS,
    )
    if DETENTE_EXIGIR_BRAZOS_CRUZADOS:
        cross_ok = arms_cross
        cross_message = "Antebrazos forman una cruz: " + ("si." if arms_cross else "no; cruza los brazos sobre el pecho.")
    else:
        cross_ok = True
        cross_message = "Comprobacion de cruz desactivada (solo diagnostico)."
    comentarios.append((cross_ok, cross_message))

    detectada = all(ok for ok, _ in comentarios)
    return EvaluacionPose("DETENTE", detectada, comentarios)



# -----------------------------------------------------
# 6.3. FUNCION COMUN PARA LOS GIROS
# -----------------------------------------------------
def evaluar_pose_giro(puntos, puntos_mundo, forma_imagen, lado_activo, nombre_accion):
    """Evalua un giro usando el brazo activo hacia el centro del pecho.

    lado_activo='right': mano derecha anatomica (lado izquierdo de imagen espejada).
    lado_activo='left': mano izquierda anatomica (lado derecho de imagen espejada).
    El brazo contrario permanece extendido hacia abajo junto al costado.
    """
    comentarios = []
    required = [11, 12, 13, 14, 15, 16]

    if not puntos_visibles(puntos, required):
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "Muestra ambos hombros, codos y munecas a la camara.")]
        )

    points = {
        indice: posicion_en_pixeles(puntos[indice], forma_imagen)
        for indice in required
    }
    hombro_izq, hombro_der = points[11], points[12]
    codo_izq, codo_der = points[13], points[14]
    muneca_izq, muneca_der = points[15], points[16]

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20.0:
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "Encuadra el torso; la distancia entre hombros es muy pequena.")]
        )

    centro_hombros = (hombro_izq + hombro_der) / 2.0
    nivel_hombros = abs(hombro_izq[1] - hombro_der[1]) / anchura_hombros
    comentarios.append((
        nivel_hombros <= GIRO_NIVEL_HOMBROS_MAX,
        f"Hombros nivelados: {nivel_hombros:.2f}x / max {GIRO_NIVEL_HOMBROS_MAX:.2f}x."
    ))

    # Seleccionar puntos segun el brazo que realiza el gesto.
    if lado_activo == "right":
        active_shoulder_idx, active_elbow_idx, active_wrist_idx = 12, 14, 16
        rest_shoulder_idx, rest_elbow_idx, rest_wrist_idx = 11, 13, 15
        active_label, rest_label = "DER", "IZQ"
    elif lado_activo == "left":
        active_shoulder_idx, active_elbow_idx, active_wrist_idx = 11, 13, 15
        rest_shoulder_idx, rest_elbow_idx, rest_wrist_idx = 12, 14, 16
        active_label, rest_label = "IZQ", "DER"
    else:
        raise ValueError("lado_activo debe ser 'right' o 'left'.")

    hombro_activo = points[active_shoulder_idx]
    codo_activo = points[active_elbow_idx]
    muneca_activa = points[active_wrist_idx]
    hombro_reposo = points[rest_shoulder_idx]
    codo_reposo = points[rest_elbow_idx]
    muneca_reposo = points[rest_wrist_idx]

    # Signo horizontal del hombro: permite aplicar la misma geometria a ambos lados.
    signo_lateral_activo = float(np.sign(hombro_activo[0] - centro_hombros[0]))
    if signo_lateral_activo == 0.0:
        return EvaluacionPose(
            nombre_accion, False,
            comentarios + [(False, "No se puede identificar el lado del brazo activo.")]
        )

    codo_activo_hacia_fuera = (
        (codo_activo[0] - hombro_activo[0]) * signo_lateral_activo
    ) / anchura_hombros
    descenso_codo_activo = (codo_activo[1] - hombro_activo[1]) / anchura_hombros

    comentarios.append((
        GIRO_CODO_ACTIVO_HACIA_FUERA_MIN
        <= codo_activo_hacia_fuera
        <= GIRO_CODO_ACTIVO_HACIA_FUERA_MAX,
        f"{active_label} codo hacia fuera: {codo_activo_hacia_fuera:+.2f}x / "
        f"{GIRO_CODO_ACTIVO_HACIA_FUERA_MIN:.2f}-{GIRO_CODO_ACTIVO_HACIA_FUERA_MAX:.2f}x."
    ))
    comentarios.append((
        GIRO_CODO_ACTIVO_DEBAJO_HOMBRO_MIN
        <= descenso_codo_activo
        <= GIRO_CODO_ACTIVO_DEBAJO_HOMBRO_MAX,
        f"{active_label} codo debajo del hombro: {descenso_codo_activo:+.2f}x / "
        f"{GIRO_CODO_ACTIVO_DEBAJO_HOMBRO_MIN:.2f}-{GIRO_CODO_ACTIVO_DEBAJO_HOMBRO_MAX:.2f}x."
    ))

    angulo_codo_activo = calcular_angulo(
        puntos_mundo[active_shoulder_idx],
        puntos_mundo[active_elbow_idx],
        puntos_mundo[active_wrist_idx],
    )
    angle_ok = (
        angulo_codo_activo is not None
        and GIRO_ANGULO_CODO_ACTIVO_MIN
        <= angulo_codo_activo
        <= GIRO_ANGULO_CODO_ACTIVO_MAX
    )
    texto_angulo = (
        f"{angulo_codo_activo:.1f} grados / "
        f"{GIRO_ANGULO_CODO_ACTIVO_MIN:.0f}-{GIRO_ANGULO_CODO_ACTIVO_MAX:.0f} grados."
        if angulo_codo_activo is not None else "no disponible."
    )
    comentarios.append((angle_ok, f"{active_label} angulo del codo: {texto_angulo}"))

    # Desde el codo, el antebrazo debe apuntar horizontalmente hacia el centro.
    desplazamiento_hacia_dentro = (muneca_activa[0] - codo_activo[0]) * (-signo_lateral_activo)
    distancia_hacia_dentro = desplazamiento_hacia_dentro / anchura_hombros
    forearm_vertical_delta = abs(muneca_activa[1] - codo_activo[1])
    forearm_angle_from_horizontal = math.degrees(
        math.atan2(forearm_vertical_delta, max(desplazamiento_hacia_dentro, 1e-6))
    )

    comentarios.append((
        GIRO_ANTEBRAZO_HACIA_DENTRO_MIN <= distancia_hacia_dentro <= GIRO_ANTEBRAZO_HACIA_DENTRO_MAX,
        f"{active_label} antebrazo hacia dentro: {distancia_hacia_dentro:+.2f}x / "
        f"{GIRO_ANTEBRAZO_HACIA_DENTRO_MIN:.2f}-{GIRO_ANTEBRAZO_HACIA_DENTRO_MAX:.2f}x."
    ))
    comentarios.append((
        desplazamiento_hacia_dentro > 0
        and forearm_angle_from_horizontal <= GIRO_ANGULO_HORIZONTAL_ANTEBRAZO_MAX,
        f"{active_label} antebrazo recto hacia el pecho: desviacion "
        f"{forearm_angle_from_horizontal:.1f} grados / "
        f"max {GIRO_ANGULO_HORIZONTAL_ANTEBRAZO_MAX:.1f}."
    ))

    wrist_inside_shoulders = (
        min(hombro_izq[0], hombro_der[0]) - anchura_hombros * 0.05
        <= muneca_activa[0]
        <= max(hombro_izq[0], hombro_der[0]) + anchura_hombros * 0.05
    )
    desviacion_muneca_centro = abs(muneca_activa[0] - centro_hombros[0]) / anchura_hombros
    comentarios.append((
        wrist_inside_shoulders
        and desviacion_muneca_centro <= GIRO_DESVIACION_MUNECA_CENTRO_MAX,
        f"{active_label} muneca cerca del centro del pecho: {desviacion_muneca_centro:.2f}x / "
        f"max {GIRO_DESVIACION_MUNECA_CENTRO_MAX:.2f}x; "
        f"entre hombros: {'si' if wrist_inside_shoulders else 'no'}."
    ))

    descenso_muneca_pecho = (muneca_activa[1] - centro_hombros[1]) / anchura_hombros
    comentarios.append((
        GIRO_MUNECA_DEBAJO_HOMBROS_MIN <= descenso_muneca_pecho <= GIRO_MUNECA_DEBAJO_HOMBROS_MAX,
        f"{active_label} muneca a la altura del pecho: {descenso_muneca_pecho:+.2f}x / "
        f"{GIRO_MUNECA_DEBAJO_HOMBROS_MIN:.2f}-{GIRO_MUNECA_DEBAJO_HOMBROS_MAX:.2f}x."
    ))

    # El brazo opuesto permanece extendido y junto al costado.
    descenso_codo_reposo = (codo_reposo[1] - hombro_reposo[1]) / anchura_hombros
    muneca_debajo_codo_reposo = (muneca_reposo[1] - codo_reposo[1]) / anchura_hombros
    desviacion_codo_reposo = abs(codo_reposo[0] - hombro_reposo[0]) / anchura_hombros
    desviacion_muneca_reposo = abs(muneca_reposo[0] - hombro_reposo[0]) / anchura_hombros

    comentarios.append((
        descenso_codo_reposo >= GIRO_CODO_REPOSO_DEBAJO_HOMBRO_MIN,
        f"{rest_label} codo hacia abajo: {descenso_codo_reposo:+.2f}x / "
        f"min {GIRO_CODO_REPOSO_DEBAJO_HOMBRO_MIN:.2f}x."
    ))
    comentarios.append((
        muneca_debajo_codo_reposo >= GIRO_MUNECA_REPOSO_DEBAJO_CODO_MIN,
        f"{rest_label} muneca debajo del codo: {muneca_debajo_codo_reposo:+.2f}x / "
        f"min {GIRO_MUNECA_REPOSO_DEBAJO_CODO_MIN:.2f}x."
    ))
    comentarios.append((
        desviacion_codo_reposo <= GIRO_DESVIACION_BRAZO_REPOSO_MAX
        and desviacion_muneca_reposo <= GIRO_DESVIACION_BRAZO_REPOSO_MAX,
        f"{rest_label} brazo junto al costado: codo {desviacion_codo_reposo:.2f}x, "
        f"muneca {desviacion_muneca_reposo:.2f}x / max {GIRO_DESVIACION_BRAZO_REPOSO_MAX:.2f}x."
    ))

    angulo_codo_reposo = calcular_angulo(
        puntos_mundo[rest_shoulder_idx],
        puntos_mundo[rest_elbow_idx],
        puntos_mundo[rest_wrist_idx],
    )
    angulo_reposo_correcto = (
        angulo_codo_reposo is not None
        and angulo_codo_reposo >= GIRO_ANGULO_CODO_REPOSO_MIN
    )
    texto_angulo_reposo = (
        f"{angulo_codo_reposo:.1f} grados / minimo {GIRO_ANGULO_CODO_REPOSO_MIN:.0f}."
        if angulo_codo_reposo is not None else "no disponible."
    )
    comentarios.append((angulo_reposo_correcto, f"{rest_label} brazo de reposo extendido: {texto_angulo_reposo}"))

    detectada = all(ok for ok, _ in comentarios)
    return EvaluacionPose(nombre_accion, detectada, comentarios)


# -----------------------------------------------------
# 6.4. GIRO_DERECHA Y GIRO_IZQUIERDA
# -----------------------------------------------------
def evaluar_pose_giro_derecha(puntos, puntos_mundo, forma_imagen):
    """Giro a la derecha: brazo anatomico derecho cruza hacia el pecho."""
    return evaluar_pose_giro(
        puntos, puntos_mundo, forma_imagen,
        lado_activo="right", nombre_accion="GIRO_DERECHA",
    )


def evaluar_pose_giro_izquierda(puntos, puntos_mundo, forma_imagen):
    """Giro a la izquierda: espejo geometrico de GIRO_DERECHA."""
    return evaluar_pose_giro(
        puntos, puntos_mundo, forma_imagen,
        lado_activo="left", nombre_accion="GIRO_IZQUIERDA",
    )


# -----------------------------------------------------
# 6.5. SIGUEME
# -----------------------------------------------------
def evaluar_pose_sigueme(puntos, puntos_mundo, forma_imagen):
    """Evalua SIGUEME: ambos brazos elevados por encima de la cabeza.

    Geometria:
      - hombros aproximadamente nivelados;
      - codos hacia fuera y casi alineados con la linea hombro-hombro;
      - las dos munecas por encima de los puntos faciales visibles;
      - antebrazos ascendentes, casi verticales, con hasta 20 grados
        de inclinacion hacia el interior del cuerpo.

    Pose Landmarker no entrega el centro de la palma. Se utiliza el punto
    WRIST como aproximacion de la base de la mano; Hand Landmarker podria
    refinarlo posteriormente sin cambiar esta arquitectura de evaluadores.
    """
    nombre_accion = "SIGUEME"
    comentarios = []
    required = [11, 12, 13, 14, 15, 16]

    if not puntos_visibles(puntos, required):
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "Muestra ambos hombros, codos y munecas a la camara.")]
        )

    # Ojos obligatorios; nariz y orejas se incorporan si son visibles.
    puntos_cara_requeridos = [2, 5]
    if not all(puntos[i].visibility >= SIGUEME_VISIBILIDAD_CARA_MIN for i in puntos_cara_requeridos):
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "No se distinguen ambos ojos; mantén el rostro visible.")]
        )

    indices_cara = [0, 2, 5, 7, 8]
    alturas_cara_visibles = [
        float(puntos[i].y) * forma_imagen[0]
        for i in indices_cara
        if puntos[i].visibility >= SIGUEME_VISIBILIDAD_CARA_MIN
    ]
    if len(alturas_cara_visibles) < 2:
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "No hay suficientes puntos faciales para establecer la altura de la cabeza.")]
        )

    points = {
        indice: posicion_en_pixeles(puntos[indice], forma_imagen)
        for indice in required
    }
    hombro_izq, hombro_der = points[11], points[12]
    codo_izq, codo_der = points[13], points[14]
    muneca_izq, muneca_der = points[15], points[16]

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20.0:
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "Encuadra el torso; la anchura entre hombros es demasiado pequena.")]
        )

    centro_hombros_x = (hombro_izq[0] + hombro_der[0]) / 2.0
    signo_lateral_izq = float(np.sign(hombro_izq[0] - centro_hombros_x))
    signo_lateral_der = float(np.sign(hombro_der[0] - centro_hombros_x))
    if signo_lateral_izq == 0.0 or signo_lateral_der == 0.0:
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "No se pueden distinguir los lados del cuerpo.")]
        )

    # 1) Los hombros deben quedar aproximadamente nivelados.
    nivel_hombros = abs(hombro_izq[1] - hombro_der[1]) / anchura_hombros
    comentarios.append((
        nivel_hombros <= SIGUEME_NIVEL_HOMBROS_MAX,
        f"Hombros nivelados: {nivel_hombros:.2f}x / max {SIGUEME_NIVEL_HOMBROS_MAX:.2f}x."
    ))

    # 2) Los codos deben sobresalir lateralmente de cada hombro.
    datos_codos = (
        ("IZQ", hombro_izq, codo_izq, signo_lateral_izq),
        ("DER", hombro_der, codo_der, signo_lateral_der),
    )
    valores_codos_hacia_fuera = {}
    for etiqueta, shoulder, elbow, side_sign in datos_codos:
        outward = ((elbow[0] - shoulder[0]) * side_sign) / anchura_hombros
        valores_codos_hacia_fuera[etiqueta] = outward
        comentarios.append((
            outward >= SIGUEME_CODO_HACIA_FUERA_MIN,
            f"{etiqueta} codo hacia fuera: {outward:.2f}x / minimo {SIGUEME_CODO_HACIA_FUERA_MIN:.2f}x."
        ))

        # El brazo superior hombro-codo debe estar casi horizontal.
        dx = abs(elbow[0] - shoulder[0])
        dy = abs(elbow[1] - shoulder[1])
        angulo_brazo_superior = math.degrees(math.atan2(dy, max(dx, 1e-6)))
        comentarios.append((
            angulo_brazo_superior <= SIGUEME_ANGULO_HORIZONTAL_BRAZO_SUPERIOR_MAX,
            f"{etiqueta} brazo superior horizontal: {angulo_brazo_superior:.1f}° / "
            f"max {SIGUEME_ANGULO_HORIZONTAL_BRAZO_SUPERIOR_MAX:.1f}°."
        ))

    # 3) Codos y hombros deben aproximar una sola linea horizontal.
    # Se prolonga la linea que une los hombros hasta la X de cada codo.
    diferencia_x_hombros = hombro_der[0] - hombro_izq[0]
    if abs(diferencia_x_hombros) < 1e-6:
        return EvaluacionPose(
            nombre_accion, False,
            comentarios + [(False, "No se puede calcular la linea horizontal de hombros.")]
        )

    def altura_esperada_en_linea_hombros(valor_x):
        ratio = (valor_x - hombro_izq[0]) / diferencia_x_hombros
        return hombro_izq[1] + ratio * (hombro_der[1] - hombro_izq[1])

    error_linea_codo_izq = abs(
        codo_izq[1] - altura_esperada_en_linea_hombros(codo_izq[0])
    ) / anchura_hombros
    error_linea_codo_der = abs(
        codo_der[1] - altura_esperada_en_linea_hombros(codo_der[0])
    ) / anchura_hombros

    comentarios.append((
        error_linea_codo_izq <= SIGUEME_DESVIACION_LINEA_CODOS_MAX,
        f"IZQ codo alineado con hombros: desviacion {error_linea_codo_izq:.2f}x / "
        f"max {SIGUEME_DESVIACION_LINEA_CODOS_MAX:.2f}x."
    ))
    comentarios.append((
        error_linea_codo_der <= SIGUEME_DESVIACION_LINEA_CODOS_MAX,
        f"DER codo alineado con hombros: desviacion {error_linea_codo_der:.2f}x / "
        f"max {SIGUEME_DESVIACION_LINEA_CODOS_MAX:.2f}x."
    ))

    # 4) Las dos munecas deben quedar por encima de los puntos faciales
    # visibles (ojos obligatorios y nariz/orejas cuando estan disponibles).
    altura_superior_cara = min(alturas_cara_visibles)
    datos_munecas = (
        ("IZQ", hombro_izq, codo_izq, muneca_izq, signo_lateral_izq),
        ("DER", hombro_der, codo_der, muneca_der, signo_lateral_der),
    )
    for etiqueta, shoulder, elbow, wrist, side_sign in datos_munecas:
        muneca_sobre_cara = (altura_superior_cara - wrist[1]) / anchura_hombros
        comentarios.append((
            muneca_sobre_cara >= SIGUEME_MUNECA_SOBRE_CARA_MIN,
            f"{etiqueta} muneca sobre puntos de la cara: {muneca_sobre_cara:+.2f}x / "
            f"minimo {SIGUEME_MUNECA_SOBRE_CARA_MIN:.2f}x."
        ))

        # 5) Antebrazo ascendente y casi vertical. El angulo firmado se
        # mide desde la vertical: positivo = inclinado hacia el centro.
        rise = (elbow[1] - wrist[1]) / anchura_hombros
        desplazamiento_hacia_dentro = (wrist[0] - elbow[0]) * (-side_sign)
        angulo_hacia_dentro = math.degrees(math.atan2(desplazamiento_hacia_dentro, max(elbow[1] - wrist[1], 1e-6)))
        comentarios.append((
            rise >= SIGUEME_ELEVACION_ANTEBRAZO_MIN,
            f"{etiqueta} antebrazo asciende: {rise:.2f}x / minimo {SIGUEME_ELEVACION_ANTEBRAZO_MIN:.2f}x."
        ))
        comentarios.append((
            SIGUEME_ANGULO_ANTEBRAZO_HACIA_DENTRO_MIN <= angulo_hacia_dentro <= SIGUEME_ANGULO_ANTEBRAZO_HACIA_DENTRO_MAX
            and rise > 0.0,
            f"{etiqueta} antebrazo vertical: inclinacion hacia dentro {angulo_hacia_dentro:.1f}° / "
            f"{SIGUEME_ANGULO_ANTEBRAZO_HACIA_DENTRO_MIN:.0f} a {SIGUEME_ANGULO_ANTEBRAZO_HACIA_DENTRO_MAX:.0f}°."
        ))

    detectada = all(ok for ok, _ in comentarios)
    return EvaluacionPose(nombre_accion, detectada, comentarios)


# -----------------------------------------------------
# 6.6. OMG: EASTER EGG VISUAL (NO PUBLICA EN ROS)
# -----------------------------------------------------
def evaluar_pose_omg(puntos, puntos_mundo, forma_imagen):
    """Reconoce OMG mediante dos triangulos aproximadamente isosceles.

    Para cada brazo:
      - el codo se desplaza hacia fuera respecto al hombro;
      - la muneca vuelve hacia el centro, formando el tercer vertice;
      - codo y muneca quedan por encima del hombro, con la muneca por encima
        del codo;
      - las longitudes hombro-codo y codo-muneca son parecidas;
      - el codo sobresale de la linea imaginaria hombro-muneca.

    Finalmente, se comprueba que ambos triangulos tengan una forma y altura
    similares y que las munecas queden relativamente juntas sobre el centro.
    Esta pose es exclusivamente visual y nunca se publica en ROS.
    """
    nombre_pose = "OMG"
    comentarios = []
    requeridos = [11, 12, 13, 14, 15, 16]

    if not all(
        puntos[indice].visibility >= OMG_VISIBILIDAD_BRAZOS_MIN
        for indice in requeridos
    ):
        return EvaluacionPose(
            nombre_pose, False,
            [(False, "Muestra ambos hombros, codos y munecas a la camara.")]
        )

    points = {
        indice: posicion_en_pixeles(puntos[indice], forma_imagen)
        for indice in requeridos
    }
    hombro_izq, hombro_der = points[11], points[12]
    codo_izq, codo_der = points[13], points[14]
    muneca_izq, muneca_der = points[15], points[16]

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20.0:
        return EvaluacionPose(
            nombre_pose, False,
            [(False, "Encuadra el torso; la distancia entre hombros es muy pequena.")]
        )

    centro_hombros_x = (hombro_izq[0] + hombro_der[0]) / 2.0
    datos_brazos = (
        ("IZQ", hombro_izq, codo_izq, muneca_izq),
        ("DER", hombro_der, codo_der, muneca_der),
    )
    relaciones_lados = []
    alturas_codos = []
    alturas_munecas = []

    for etiqueta, hombro, codo, muneca in datos_brazos:
        # El signo hace que "hacia fuera" y "hacia el centro" funcionen
        # igual aunque la imagen de la camara este espejada.
        signo_lateral = float(np.sign(hombro[0] - centro_hombros_x))
        if signo_lateral == 0.0:
            comentarios.append((False, f"{etiqueta}: no se identifica el lado del cuerpo."))
            continue

        vector_hombro_codo = codo - hombro
        vector_codo_muneca = muneca - codo
        vector_hombro_muneca = muneca - hombro

        longitud_hombro_codo = float(np.linalg.norm(vector_hombro_codo))
        longitud_codo_muneca = float(np.linalg.norm(vector_codo_muneca))
        longitud_base = float(np.linalg.norm(vector_hombro_muneca))
        if min(longitud_hombro_codo, longitud_codo_muneca, longitud_base) < 1.0:
            comentarios.append((False, f"{etiqueta}: triangulo demasiado pequeno o degenerado."))
            continue

        codo_hacia_fuera = (
            (codo[0] - hombro[0]) * signo_lateral / anchura_hombros
        )
        comentarios.append((
            codo_hacia_fuera >= OMG_CODO_HACIA_FUERA_MIN,
            f"{etiqueta} codo hacia fuera: {codo_hacia_fuera:.2f}x / "
            f"minimo {OMG_CODO_HACIA_FUERA_MIN:.2f}x."
        ))

        muneca_hacia_centro = (
            (muneca[0] - codo[0]) * (-signo_lateral) / anchura_hombros
        )
        comentarios.append((
            muneca_hacia_centro >= OMG_MUNECA_HACIA_CENTRO_MIN,
            f"{etiqueta} muneca vuelve hacia el centro: {muneca_hacia_centro:.2f}x / "
            f"minimo {OMG_MUNECA_HACIA_CENTRO_MIN:.2f}x."
        ))

        codo_sobre_hombro = (hombro[1] - codo[1]) / anchura_hombros
        comentarios.append((
            codo_sobre_hombro >= OMG_CODO_SOBRE_HOMBRO_MIN,
            f"{etiqueta} codo sobre hombro: {codo_sobre_hombro:.2f}x / "
            f"minimo {OMG_CODO_SOBRE_HOMBRO_MIN:.2f}x."
        ))

        muneca_sobre_hombro = (hombro[1] - muneca[1]) / anchura_hombros
        comentarios.append((
            muneca_sobre_hombro >= OMG_MUNECA_SOBRE_HOMBRO_MIN,
            f"{etiqueta} muneca sobre hombro: {muneca_sobre_hombro:.2f}x / "
            f"minimo {OMG_MUNECA_SOBRE_HOMBRO_MIN:.2f}x."
        ))

        muneca_sobre_codo = (codo[1] - muneca[1]) / anchura_hombros
        comentarios.append((
            muneca_sobre_codo >= OMG_MUNECA_SOBRE_CODO_MIN,
            f"{etiqueta} muneca sobre codo: {muneca_sobre_codo:.2f}x / "
            f"minimo {OMG_MUNECA_SOBRE_CODO_MIN:.2f}x."
        ))

        desviacion_centro = abs(muneca[0] - centro_hombros_x) / anchura_hombros
        comentarios.append((
            desviacion_centro <= OMG_MUNECA_DESVIACION_CENTRO_MAX,
            f"{etiqueta} muneca centrada: {desviacion_centro:.2f}x / "
            f"maximo {OMG_MUNECA_DESVIACION_CENTRO_MAX:.2f}x."
        ))

        # Distancia perpendicular del codo a la linea hombro-muneca.
        # Un valor suficiente garantiza que el codo sea el vertice exterior
        # y que el triangulo no colapse en una linea casi recta.
        area_doble = abs(
            vector_hombro_muneca[0] * vector_hombro_codo[1]
            - vector_hombro_muneca[1] * vector_hombro_codo[0]
        )
        altura_triangulo = (area_doble / longitud_base) / anchura_hombros
        comentarios.append((
            altura_triangulo >= OMG_ALTURA_TRIANGULO_MIN,
            f"{etiqueta} salida del codo respecto a la base: {altura_triangulo:.2f}x / "
            f"minimo {OMG_ALTURA_TRIANGULO_MIN:.2f}x."
        ))

        # En un triangulo isosceles, los dos lados que se unen en el codo
        # tienen longitudes similares. Se permite una diferencia moderada.
        relacion_lados = (
            max(longitud_hombro_codo, longitud_codo_muneca)
            / min(longitud_hombro_codo, longitud_codo_muneca)
        )
        relaciones_lados.append(relacion_lados)
        comentarios.append((
            relacion_lados <= OMG_RELACION_LADOS_TRIANGULO_MAX,
            f"{etiqueta} triangulo casi isosceles: relacion {relacion_lados:.2f} / "
            f"maximo {OMG_RELACION_LADOS_TRIANGULO_MAX:.2f}."
        ))

        alturas_codos.append(codo_sobre_hombro)
        alturas_munecas.append(muneca_sobre_hombro)

    # Comprobaciones globales de simetria entre el triangulo izquierdo y derecho.
    if len(relaciones_lados) == 2:
        diferencia_triangulos = abs(relaciones_lados[0] - relaciones_lados[1])
        comentarios.append((
            diferencia_triangulos <= OMG_SIMETRIA_TRIANGULOS_MAX,
            f"Simetria de triangulos: diferencia {diferencia_triangulos:.2f} / "
            f"maximo {OMG_SIMETRIA_TRIANGULOS_MAX:.2f}."
        ))

    if len(alturas_codos) == 2:
        diferencia_altura_codos = abs(alturas_codos[0] - alturas_codos[1])
        comentarios.append((
            diferencia_altura_codos <= OMG_SIMETRIA_ALTURA_CODOS_MAX,
            f"Simetria de altura de codos: {diferencia_altura_codos:.2f}x / "
            f"maximo {OMG_SIMETRIA_ALTURA_CODOS_MAX:.2f}x."
        ))

    if len(alturas_munecas) == 2:
        diferencia_altura_munecas = abs(alturas_munecas[0] - alturas_munecas[1])
        comentarios.append((
            diferencia_altura_munecas <= OMG_SIMETRIA_ALTURA_MUNECAS_MAX,
            f"Simetria de altura de munecas: {diferencia_altura_munecas:.2f}x / "
            f"maximo {OMG_SIMETRIA_ALTURA_MUNECAS_MAX:.2f}x."
        ))

    separacion_munecas = abs(muneca_izq[0] - muneca_der[0]) / anchura_hombros
    comentarios.append((
        OMG_SEPARACION_MUNECAS_MIN <= separacion_munecas <= OMG_SEPARACION_MUNECAS_MAX,
        f"Separacion entre munecas: {separacion_munecas:.2f}x / "
        f"{OMG_SEPARACION_MUNECAS_MIN:.2f}-{OMG_SEPARACION_MUNECAS_MAX:.2f}x."
    ))

    detectada = all(cumple for cumple, _ in comentarios)
    return EvaluacionPose(nombre_pose, detectada, comentarios)

def es_pose_adelante(puntos, puntos_mundo, forma_imagen):
    """Wrapper booleano conservado para compatibilidad con codigo anterior."""
    return evaluar_pose_adelante(puntos, puntos_mundo, forma_imagen).detectada


# -----------------------------------------------------
# 6.7. RETROCEDE
# -----------------------------------------------------
def evaluar_pose_retrocede(puntos, puntos_mundo, forma_imagen):
    """Evalua RETROCEDE: ambos brazos flexionados hacia el pecho.

    Los dos codos deben sobresalir de sus hombros. Cada antebrazo apunta
    hacia el centro del torso y las munecas se mantienen separadas, una
    a cada lado del centro, sin tocarse ni cruzarse.
    """
    nombre_accion = "RETROCEDE"
    comentarios = []
    requeridos = [11, 12, 13, 14, 15, 16]

    if not puntos_visibles(puntos, requeridos):
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "Muestra ambos hombros, codos y munecas a la camara.")]
        )

    puntos = {
        indice: posicion_en_pixeles(puntos[indice], forma_imagen)
        for indice in requeridos
    }
    hombro_izq, hombro_der = puntos[11], puntos[12]
    codo_izq, codo_der = puntos[13], puntos[14]
    muneca_izq, muneca_der = puntos[15], puntos[16]

    anchura_hombros = abs(hombro_der[0] - hombro_izq[0])
    if anchura_hombros < 20.0:
        return EvaluacionPose(
            nombre_accion, False,
            [(False, "Encuadra el torso; la distancia entre hombros es muy pequena.")]
        )

    centro_hombros = (hombro_izq + hombro_der) / 2.0
    nivel_hombros = abs(hombro_izq[1] - hombro_der[1]) / anchura_hombros
    comentarios.append((
        nivel_hombros <= RETROCEDE_NIVEL_HOMBROS_MAX,
        f"Hombros nivelados: {nivel_hombros:.2f}x / max {RETROCEDE_NIVEL_HOMBROS_MAX:.2f}x."
    ))

    datos_brazos = (
        ("IZQ", hombro_izq, codo_izq, muneca_izq, 11, 13, 15),
        ("DER", hombro_der, codo_der, muneca_der, 12, 14, 16),
    )
    signos_laterales = {}

    for etiqueta, hombro, codo, muneca, indice_hombro, indice_codo, indice_muneca in datos_brazos:
        signo_lateral = float(np.sign(hombro[0] - centro_hombros[0]))
        signos_laterales[etiqueta] = signo_lateral
        if signo_lateral == 0.0:
            comentarios.append((False, f"{etiqueta}: no se puede identificar el lado del cuerpo."))
            continue

        # Codo hacia fuera respecto al hombro.
        codo_hacia_fuera = ((codo[0] - hombro[0]) * signo_lateral) / anchura_hombros
        comentarios.append((
            RETROCEDE_CODO_HACIA_FUERA_MIN <= codo_hacia_fuera <= RETROCEDE_CODO_HACIA_FUERA_MAX,
            f"{etiqueta} codo hacia fuera: {codo_hacia_fuera:+.2f}x / "
            f"{RETROCEDE_CODO_HACIA_FUERA_MIN:.2f}-{RETROCEDE_CODO_HACIA_FUERA_MAX:.2f}x."
        ))

        # Codo ligeramente por debajo del hombro, como en los giros.
        codo_debajo = (codo[1] - hombro[1]) / anchura_hombros
        comentarios.append((
            RETROCEDE_CODO_DEBAJO_HOMBRO_MIN <= codo_debajo <= RETROCEDE_CODO_DEBAJO_HOMBRO_MAX,
            f"{etiqueta} codo debajo del hombro: {codo_debajo:+.2f}x / "
            f"{RETROCEDE_CODO_DEBAJO_HOMBRO_MIN:.2f}-{RETROCEDE_CODO_DEBAJO_HOMBRO_MAX:.2f}x."
        ))

        # Los dos codos deben estar flexionados, no extendidos como en ADELANTE.
        angulo_codo = calcular_angulo(
            puntos_mundo[indice_hombro],
            puntos_mundo[indice_codo],
            puntos_mundo[indice_muneca],
        )
        angulo_correcto = (
            angulo_codo is not None
            and RETROCEDE_ANGULO_CODO_MIN <= angulo_codo <= RETROCEDE_ANGULO_CODO_MAX
        )
        detalle_angulo = (
            f"{angulo_codo:.1f} grados / {RETROCEDE_ANGULO_CODO_MIN:.0f}-"
            f"{RETROCEDE_ANGULO_CODO_MAX:.0f} grados."
            if angulo_codo is not None else "no disponible."
        )
        comentarios.append((angulo_correcto, f"{etiqueta} angulo del codo: {detalle_angulo}"))

        # Muneca desplazada desde el hombro hacia el centro del pecho.
        muneca_hacia_centro = ((hombro[0] - muneca[0]) * signo_lateral) / anchura_hombros
        comentarios.append((
            RETROCEDE_MUNECA_HACIA_CENTRO_MIN <= muneca_hacia_centro <= RETROCEDE_MUNECA_HACIA_CENTRO_MAX,
            f"{etiqueta} muneca hacia el centro: {muneca_hacia_centro:+.2f}x / "
            f"{RETROCEDE_MUNECA_HACIA_CENTRO_MIN:.2f}-{RETROCEDE_MUNECA_HACIA_CENTRO_MAX:.2f}x."
        ))

        # El antebrazo debe dirigirse hacia dentro, aproximadamente horizontal.
        desplazamiento_hacia_dentro = (muneca[0] - codo[0]) * (-signo_lateral)
        diferencia_vertical = abs(muneca[1] - codo[1])
        angulo_desde_horizontal = math.degrees(
            math.atan2(diferencia_vertical, max(desplazamiento_hacia_dentro, 1e-6))
        )
        antebrazo_hacia_dentro = desplazamiento_hacia_dentro > 0.0
        comentarios.append((
            antebrazo_hacia_dentro and angulo_desde_horizontal <= RETROCEDE_ANTEBRAZO_HORIZONTAL_MAX,
            f"{etiqueta} antebrazo hacia el pecho: desviacion {angulo_desde_horizontal:.1f} grados / "
            f"max {RETROCEDE_ANTEBRAZO_HORIZONTAL_MAX:.1f} grados."
        ))

        # Ambas munecas deben quedar en la zona del pecho.
        altura_muneca_pecho = (muneca[1] - centro_hombros[1]) / anchura_hombros
        comentarios.append((
            RETROCEDE_MUNECA_PECHO_MIN <= altura_muneca_pecho <= RETROCEDE_MUNECA_PECHO_MAX,
            f"{etiqueta} muneca a la altura del pecho: {altura_muneca_pecho:+.2f}x / "
            f"{RETROCEDE_MUNECA_PECHO_MIN:.2f}-{RETROCEDE_MUNECA_PECHO_MAX:.2f}x."
        ))

    # Las munecas deben dejar una separacion pequena, pero no juntarse ni
    # cruzarse. Esto mantiene ambas manos ligeramente a los lados del pecho.
    separacion_munecas = abs(muneca_izq[0] - muneca_der[0]) / anchura_hombros
    separacion_correcta = (
        RETROCEDE_SEPARACION_MUNECAS_MIN
        <= separacion_munecas
        <= RETROCEDE_SEPARACION_MUNECAS_MAX
    )
    comentarios.append((
        separacion_correcta,
        f"Separacion entre munecas: {separacion_munecas:.2f}x / "
        f"{RETROCEDE_SEPARACION_MUNECAS_MIN:.2f}-{RETROCEDE_SEPARACION_MUNECAS_MAX:.2f}x."
    ))

    # Comprobacion de que cada muneca permanezca en su mitad correspondiente
    # de la imagen, evitando que los brazos se crucen entre si.
    muneca_izq_en_su_lado = (muneca_izq[0] - centro_hombros[0]) * signos_laterales["IZQ"] > 0
    muneca_der_en_su_lado = (muneca_der[0] - centro_hombros[0]) * signos_laterales["DER"] > 0
    lados_correctos = (
        muneca_izq_en_su_lado and muneca_der_en_su_lado
        if RETROCEDE_EXIGIR_MUNECAS_EN_LADOS_OPUESTOS else True
    )
    comentarios.append((
        lados_correctos,
        "Las munecas permanecen a lados opuestos del centro del pecho: "
        + ("si." if lados_correctos else "no; separa las manos sin cruzarlas.")
    ))

    detectada = all(cumple for cumple, _ in comentarios)
    return EvaluacionPose(nombre_accion, detectada, comentarios)


# La clave es el texto que recibira el suscriptor en /action_pose.
# ADELANTE avanza; RETROCEDE retrocede; DETENTE detiene; los giros cambian de direccion.
# Para agregar un gesto: define su evaluador
# y registralo aqui, sin modificar la interfaz ni la maquina de estados.
# -----------------------------------------------------
# 6.8. REGISTRO Y SELECCION DE EVALUADORES
# -----------------------------------------------------
EVALUADORES_POSES_ACCION = {
    "ADELANTE": evaluar_pose_adelante,
    "SIGUEME": evaluar_pose_sigueme,
    "DETENTE": evaluar_pose_detente,
    "GIRO_DERECHA": evaluar_pose_giro_derecha,
    "GIRO_IZQUIERDA": evaluar_pose_giro_izquierda,
    "RETROCEDE": evaluar_pose_retrocede,
}


def evaluar_poses_accion(puntos, puntos_mundo, forma_imagen):
    """Evalua los gestos registrados y devuelve el mejor diagnostico.

    Si alguna pose cumple todos sus criterios, se devuelve esa evaluacion.
    Si ninguna se reconoce completamente, se muestra la que tenga mayor
    proporcion de criterios cumplidos. Esto generaliza la leyenda a futuros
    gestos registrados en EVALUADORES_POSES_ACCION.
    """
    evaluaciones = [
        evaluador(puntos, puntos_mundo, forma_imagen)
        for evaluador in EVALUADORES_POSES_ACCION.values()
    ]
    if not evaluaciones:
        return None

    detectada = [evaluacion for evaluacion in evaluaciones if evaluacion.detectada]
    if detectada:
        return max(detectada, key=lambda evaluacion: evaluacion.puntuacion)

    return max(evaluaciones, key=lambda evaluacion: evaluacion.puntuacion)


# =====================================================
# 7. NODO ROS 2
# =====================================================

class NodoControlPoses(Node):
    def __init__(self):
        super().__init__("pose_control_node")

        self.cierre_solicitado = False
        self.salidas_cerradas = False

        if POSE_ACTIVADORA not in (1, 2):
            raise ValueError("POSE_ACTIVADORA debe ser 1 o 2.")

        archivo_modelo = Path(RUTA_MODELO)
        if not archivo_modelo.is_file():
            raise FileNotFoundError(
                f"No se encontro el modelo de MediaPipe: {RUTA_MODELO}"
            )

        # -------------------------------------------------
        # 7.1. PUBLISHERS ROS 2
        # -------------------------------------------------
        # Este nodo no necesita subscribers: obtiene los datos directamente
        # de la camara y publica el permiso y la orden de movimiento.
        # Transient local conserva el ultimo estado para suscriptores tardios.
        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publicador_control_pose = self.create_publisher(
            Bool,
            "/pose_control",
            qos,
        )

        # /action_pose representa el estado actual de accion. TRANSIENT_LOCAL
        # conserva el ultimo valor (DETENTE/ADELANTE) para suscriptores tardios.
        action_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.publicador_pose_accion = self.create_publisher(
            String,
            "/action_pose",
            action_qos,
        )

        self.detector_movimiento_activo = False

        # Estado inicial seguro: primero se publica DETENTE y despues False.
        # La navegacion debe arrancar detenida incluso antes de activar gestos.
        self.publicar_pose_accion("DETENTE", forzar=True, reproducir_aviso=False)
        self.publicar_estado_control()

        # -------------------------------------------------
        # 7.2. INICIALIZACION DE MEDIAPIPE Y CAMARA
        # -------------------------------------------------
        # Configurar MediaPipe Pose Landmarker en modo VIDEO.
        opciones_base = python.BaseOptions(model_asset_path=str(archivo_modelo))
        opciones = vision.PoseLandmarkerOptions(
            base_options=opciones_base,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector_pose = vision.PoseLandmarker.create_from_options(opciones)

        # Abrir camara.
        self.camara = cv2.VideoCapture(ID_CAMARA)
        if not self.camara.isOpened():
            self.detector_pose.close()
            raise RuntimeError(f"No se pudo abrir la camara {ID_CAMARA}.")

        # Imagen opcional del easter egg OMG. IMREAD_UNCHANGED conserva el
        # canal alfa de PNG para permitir una superposicion con transparencia.
        archivo_imagen_omg = Path(RUTA_IMAGEN_OMG)
        self.imagen_omg = (
            cv2.imread(str(archivo_imagen_omg), cv2.IMREAD_UNCHANGED)
            if archivo_imagen_omg.is_file() else None
        )
        if self.imagen_omg is None:
            self.get_logger().warning(
                f"No se pudo cargar la imagen OMG: {RUTA_IMAGEN_OMG}. "
                "La pose se reconocera, pero no se mostrara la imagen."
            )
        else:
            self.get_logger().info(f"Imagen OMG cargada: {RUTA_IMAGEN_OMG}")

        # -------------------------------------------------
        # 7.3. ESTADOS INTERNOS DEL RECONOCEDOR
        # -------------------------------------------------
        # Historial de angulos, usado para la visualizacion.
        self.historial_angulo_izquierdo = deque(maxlen=TAMANO_HISTORIAL_ANGULOS)
        self.historial_angulo_derecho = deque(maxlen=TAMANO_HISTORIAL_ANGULOS)

        # Maquina de estados del gesto.
        self.inicio_mantener_pose = None
        self.ultima_vez_pose_vista = None
        self.inicio_liberacion_pose = None
        self.esperar_liberar_pose = False

        # Estado del reconocedor de poses de movimiento.
        self.accion_candidata = None
        self.inicio_accion_candidata = None
        self.ultima_vez_accion_vista = None
        self.accion_candidata_confirmada = False
        # Solo cambia cuando se publica realmente una pose detectada y confirmada.
        # No se modifica por DETENTE forzado al iniciar, pausar o cerrar.
        self.ultima_accion_enviada = None

        # Temporizacion independiente de OMG. Esta pose es solo visual:
        # nunca se convierte en un mensaje de /action_pose.
        self.inicio_pose_omg = None
        self.ultima_vez_pose_omg = None
        self.pose_omg_confirmada = False

        # -------------------------------------------------
        # 7.4. SONIDOS Y NOTIFICACIONES
        # -------------------------------------------------
        # Herramientas opcionales del escritorio Ubuntu. Se ejecutan de
        # forma asincrona para no bloquear el procesamiento de la camara.
        self.reproductor_audio = shutil.which("pw-play") or shutil.which("aplay")
        self.enviar_notificacion = shutil.which("notify-send")
        if SONIDO_HABILITADO:
            try:
                # Activacion: dos tonos ascendentes. Desactivacion: dos tonos descendentes.
                crear_archivo_tonos(SONIDO_ACTIVACION, (660, 880))
                crear_archivo_tonos(SONIDO_DESACTIVACION, (440, 330))
            except OSError as error:
                self.get_logger().warning(
                    f"No se pudieron preparar los sonidos de estado: {error}"
                )

        # -------------------------------------------------
        # 7.5. RENDIMIENTO Y TEMPORIZADOR PRINCIPAL
        # -------------------------------------------------
        # Contadores de rendimiento.
        self.tiempo_inicio = time.monotonic()
        self.contador_cuadros = 0
        self.cuadros_por_segundo = 0.0
        self.ultima_marca_tiempo_ms = 0
        self.fallo_camara = False

        self.get_logger().info("Nodo de reconocimiento corporal iniciado.")
        self.get_logger().info(f"Modelo: {archivo_modelo}")
        self.get_logger().info(f"Pose activadora seleccionada: {POSE_ACTIVADORA}")
        self.get_logger().info("Publicando estado Bool en /pose_control.")
        self.get_logger().info("Publicando gestos String en /action_pose cuando el detector esta activo.")
        self.get_logger().info(
            "Pose OMG habilitada como easter egg visual; no publica en /action_pose."
        )
        if EVALUADORES_POSES_ACCION:
            self.get_logger().info(
                "Poses de movimiento registradas: "
                + ", ".join(EVALUADORES_POSES_ACCION.keys())
            )
        else:
            self.get_logger().info(
                "Aun no hay poses de movimiento registradas; /action_pose "
                "permanecera sin mensajes hasta agregar clasificadores."
            )
        if SONIDO_HABILITADO and self.reproductor_audio is None:
            self.get_logger().warning(
                "No se encontro pw-play ni aplay; los avisos sonoros estaran desactivados."
            )
        if NOTIFICACIONES_ESCRITORIO_HABILITADAS and self.enviar_notificacion is None:
            self.get_logger().warning(
                "No se encontro notify-send; las notificaciones de escritorio estaran desactivadas."
            )
        self.get_logger().info("Presiona Q o ESC en la ventana para salir.")

        # El procesamiento se ejecuta dentro del ciclo del executor ROS.
        # El tiempo real efectivo depende de la camara y del modelo elegido.
        self.temporizador = self.create_timer(1.0 / 30.0, self.procesar_cuadro)

    # -----------------------------------------------------
    # 7.6. PUBLICACION DE TOPICOS ROS 2
    # -----------------------------------------------------
    def publicar_estado_control(self):
        mensaje = Bool()
        mensaje.data = bool(self.detector_movimiento_activo)
        self.publicador_control_pose.publish(mensaje)

    def publicar_pose_accion(self, nombre_accion, forzar=False, reproducir_aviso=True):
        """Publica el estado/orden actual de /action_pose.

        forzar=True permite publicar DETENTE durante el arranque, la desactivacion
        o el cierre, aunque detector_movimiento_activo ya sea False.
        """
        if (not self.detector_movimiento_activo and not forzar) or not nombre_accion:
            return

        mensaje = String()
        mensaje.data = str(nombre_accion).strip().upper()
        self.publicador_pose_accion.publish(mensaje)
        self.get_logger().info(f"ESTADO /action_pose: {mensaje.data}")

        if reproducir_aviso:
            self.reproducir_aviso_accion(mensaje.data)

    # -----------------------------------------------------
    # 7.7. REPRODUCCION DE SONIDOS Y AVISOS
    # -----------------------------------------------------
    def reproducir_archivo_sonido(self, archivo_sonido):
        """Reproduce un WAV de forma asincrona, sin bloquear la camara."""
        if not SONIDO_HABILITADO:
            return
        if not self.reproductor_audio:
            self.get_logger().warning(
                "No se encontro pw-play ni aplay; no se pudo reproducir el aviso."
            )
            return
        if not archivo_sonido.is_file():
            self.get_logger().warning(f"No existe el sonido: {archivo_sonido}")
            return
        try:
            subprocess.Popen(
                [self.reproductor_audio, str(archivo_sonido)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError as error:
            self.get_logger().warning(f"No se pudo reproducir el sonido: {error}")

    def reproducir_aviso_accion(self, nombre_accion):
        """ADELANTE y otras acciones activas usan tono ascendente; DETENTE usa descenso."""
        normalized_name = str(nombre_accion).strip().upper()
        archivo_sonido = SONIDO_DESACTIVACION if normalized_name == "DETENTE" else SONIDO_ACTIVACION
        self.reproducir_archivo_sonido(archivo_sonido)

    def reproducir_aviso_estado(self, habilitado):
        """Reproduce sonido y muestra una notificacion sin bloquear el nodo."""
        if habilitado:
            archivo_sonido = SONIDO_ACTIVACION
            titulo = "Detector de poses activado"
            body = "Maya ya puede recibir gestos de movimiento."
        else:
            archivo_sonido = SONIDO_DESACTIVACION
            titulo = "Detector de poses desactivado"
            body = "La deteccion de gestos de movimiento esta pausada."

        self.reproducir_archivo_sonido(archivo_sonido)

        if NOTIFICACIONES_ESCRITORIO_HABILITADAS and self.enviar_notificacion:
            try:
                subprocess.Popen(
                    [
                        self.enviar_notificacion,
                        "--app-name=Pose Control",
                        "--expire-time=2500",
                        titulo,
                        body,
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError as error:
                self.get_logger().warning(
                    f"No se pudo mostrar la notificacion de escritorio: {error}"
                )

    # -----------------------------------------------------
    # 7.8. ESTADOS Y TEMPORIZACION DE POSES
    # -----------------------------------------------------
    def reiniciar_seguimiento_pose_accion(self):
        """Limpia la deteccion actual, conservando la ultima pose enviada."""
        self.accion_candidata = None
        self.inicio_accion_candidata = None
        self.ultima_vez_accion_vista = None
        self.accion_candidata_confirmada = False

    def actualizar_pose_accion(self, accion_detectada):
        """Confirma temporalmente una pose y publica su nombre una sola vez."""
        if not self.detector_movimiento_activo or self.esperar_liberar_pose:
            self.reiniciar_seguimiento_pose_accion()
            return

        tiempo_actual = time.monotonic()

        if accion_detectada is not None:
            if accion_detectada != self.accion_candidata:
                self.accion_candidata = accion_detectada
                self.inicio_accion_candidata = tiempo_actual
                self.accion_candidata_confirmada = False

            self.ultima_vez_accion_vista = tiempo_actual

            tiempo_confirmacion = TIEMPOS_CONFIRMACION_POSES.get(
                self.accion_candidata, 1.00
            )

            if (
                self.inicio_accion_candidata is not None
                and tiempo_actual - self.inicio_accion_candidata >= tiempo_confirmacion
                and not self.accion_candidata_confirmada
            ):
                self.publicar_pose_accion(accion_detectada)
                # Esta es la unica asignacion de la ultima pose enviada:
                # se ejecuta despues de publicar el String ya confirmado.
                self.ultima_accion_enviada = accion_detectada
                self.accion_candidata_confirmada = True

        elif (
            self.accion_candidata is not None
            and self.ultima_vez_accion_vista is not None
            and tiempo_actual - self.ultima_vez_accion_vista >= TOLERANCIA_PERDIDA_POSE_ACCION
        ):
            self.reiniciar_seguimiento_pose_accion()

    def reiniciar_estado_omg(self):
        """Reinicia el seguimiento temporal de OMG sin publicar ningun mensaje."""
        self.inicio_pose_omg = None
        self.ultima_vez_pose_omg = None
        self.pose_omg_confirmada = False

    def actualizar_estado_omg(self, pose_omg_detectada):
        """Confirma OMG durante un breve intervalo, sin generar publicaciones ROS."""
        if not self.detector_movimiento_activo or self.esperar_liberar_pose:
            self.reiniciar_estado_omg()
            return

        tiempo_actual = time.monotonic()
        if pose_omg_detectada:
            self.ultima_vez_pose_omg = tiempo_actual
            if self.inicio_pose_omg is None:
                self.inicio_pose_omg = tiempo_actual

            if tiempo_actual - self.inicio_pose_omg >= OMG_TIEMPO_CONFIRMACION:
                self.pose_omg_confirmada = True

        elif (
            self.inicio_pose_omg is not None
            and self.ultima_vez_pose_omg is not None
            and tiempo_actual - self.ultima_vez_pose_omg >= OMG_TOLERANCIA_PERDIDA
        ):
            self.reiniciar_estado_omg()

    def actualizar_estado_gesto(self, pose_activadora_detectada):
        tiempo_actual = time.monotonic()

        if self.esperar_liberar_pose:
            if not pose_activadora_detectada:
                if self.inicio_liberacion_pose is None:
                    self.inicio_liberacion_pose = tiempo_actual
                elif (
                    tiempo_actual - self.inicio_liberacion_pose
                    >= TOLERANCIA_LIBERACION_POSE
                ):
                    self.esperar_liberar_pose = False
                    self.inicio_liberacion_pose = None
                    self.get_logger().debug("Pose liberada; gesto habilitado.")
            else:
                self.inicio_liberacion_pose = None
            return

        if pose_activadora_detectada:
            self.ultima_vez_pose_vista = tiempo_actual

            if self.inicio_mantener_pose is None:
                self.inicio_mantener_pose = tiempo_actual
                self.get_logger().info("Pose activadora detectada; manten la posicion.")

            elif tiempo_actual - self.inicio_mantener_pose >= TIEMPO_MANTENER_POSE_ACTIVADORA:
                self.detector_movimiento_activo = not self.detector_movimiento_activo
                # Al habilitar o deshabilitar, el estado inicial de acciones es DETENTE.
                self.publicar_pose_accion("DETENTE", forzar=True, reproducir_aviso=False)
                self.publicar_estado_control()
                self.reiniciar_seguimiento_pose_accion()
                self.reproducir_aviso_estado(self.detector_movimiento_activo)

                if self.detector_movimiento_activo:
                    self.get_logger().info("DETECTOR DE MOVIMIENTO ACTIVADO: /pose_control = true")
                else:
                    self.get_logger().info("DETECTOR DE MOVIMIENTO DESACTIVADO: /pose_control = false")

                self.esperar_liberar_pose = True
                self.inicio_mantener_pose = None
                self.ultima_vez_pose_vista = None
                self.inicio_liberacion_pose = None

        elif self.inicio_mantener_pose is not None:
            # Una perdida corta de puntos no reinicia inmediatamente
            # el temporizador. Se reinicia al superar la tolerancia.
            if (
                self.ultima_vez_pose_vista is not None
                and tiempo_actual - self.ultima_vez_pose_vista > TOLERANCIA_PERDIDA_POSE
            ):
                self.inicio_mantener_pose = None
                self.ultima_vez_pose_vista = None

    # =====================================================
    # 7.9. INTERFAZ DE LA VENTANA DE CAMARA
    # =====================================================
    # Todo lo relacionado con textos, colores, FPS y paneles de diagnostico
    # se mantiene agrupado aqui, separado de la evaluacion de las poses.
    def dibujar_imagen_omg(self, cuadro, puntos):
        """Superpone la imagen OMG centrada en la cara usando landmarks faciales."""
        if self.imagen_omg is None or puntos is None:
            return

        alto, ancho = cuadro.shape[:2]
        indices_cara = [
            indice for indice in range(11)
            if puntos[indice].visibility >= OMG_VISIBILIDAD_CARA_MIN
        ]
        if len(indices_cara) < 3:
            return

        coordenadas_cara = np.array([
            [puntos[indice].x * ancho, puntos[indice].y * alto]
            for indice in indices_cara
        ], dtype=float)
        x_min, y_min = np.min(coordenadas_cara, axis=0)
        x_max, y_max = np.max(coordenadas_cara, axis=0)
        anchura_cara = x_max - x_min
        if anchura_cara < 8.0:
            return

        centro_x = int(round((x_min + x_max) / 2.0))
        centro_y = int(round((y_min + y_max) / 2.0))

        imagen = self.imagen_omg
        alto_imagen, ancho_imagen = imagen.shape[:2]
        if alto_imagen <= 0 or ancho_imagen <= 0:
            return

        # El ancho se calcula a partir del ancho facial; los limites evitan
        # que una persona muy cerca de la camara cubra todo el cuadro.
        ancho_objetivo = max(24, int(round(anchura_cara * OMG_ESCALA_IMAGEN_CARA)))
        escala = min(
            ancho_objetivo / ancho_imagen,
            (ancho * 0.90) / ancho_imagen,
            (alto * 0.85) / alto_imagen,
        )
        nuevo_ancho = max(1, int(round(ancho_imagen * escala)))
        nuevo_alto = max(1, int(round(alto_imagen * escala)))
        interpolacion = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
        imagen = cv2.resize(imagen, (nuevo_ancho, nuevo_alto), interpolation=interpolacion)

        # Recorta la zona que cae dentro del cuadro para admitir imagenes
        # parcialmente fuera de los bordes sin generar indices negativos.
        x_inicio = centro_x - nuevo_ancho // 2
        y_inicio = centro_y - nuevo_alto // 2
        x_fin = x_inicio + nuevo_ancho
        y_fin = y_inicio + nuevo_alto

        cuadro_x1 = max(0, x_inicio)
        cuadro_y1 = max(0, y_inicio)
        cuadro_x2 = min(ancho, x_fin)
        cuadro_y2 = min(alto, y_fin)
        if cuadro_x1 >= cuadro_x2 or cuadro_y1 >= cuadro_y2:
            return

        imagen_x1 = cuadro_x1 - x_inicio
        imagen_y1 = cuadro_y1 - y_inicio
        imagen_x2 = imagen_x1 + (cuadro_x2 - cuadro_x1)
        imagen_y2 = imagen_y1 + (cuadro_y2 - cuadro_y1)

        region_imagen = imagen[imagen_y1:imagen_y2, imagen_x1:imagen_x2]
        region_cuadro = cuadro[cuadro_y1:cuadro_y2, cuadro_x1:cuadro_x2]

        if region_imagen.ndim == 2:
            color_imagen = cv2.cvtColor(region_imagen, cv2.COLOR_GRAY2BGR).astype(float)
            alfa = np.ones(region_imagen.shape, dtype=float)
        elif region_imagen.ndim == 3 and region_imagen.shape[2] == 4:
            color_imagen = region_imagen[:, :, :3].astype(float)
            alfa = region_imagen[:, :, 3].astype(float) / 255.0
        else:
            color_imagen = region_imagen[:, :, :3].astype(float)
            alfa = np.ones(region_imagen.shape[:2], dtype=float)

        alfa = alfa[:, :, np.newaxis]
        mezcla = color_imagen * alfa + region_cuadro.astype(float) * (1.0 - alfa)
        cuadro[cuadro_y1:cuadro_y2, cuadro_x1:cuadro_x2] = np.clip(
            mezcla, 0, 255
        ).astype(np.uint8)

    def dibujar_interfaz(
        self,
        cuadro,
        pose_actual,
        pose_activadora_detectada,
        diagnostico_pose2="",
        evaluacion_accion=None,
        estado_comentarios_accion="",
    ):
        if pose_actual is not None:
            cv2.putText(
                cuadro,
                "BODY DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        if self.detector_movimiento_activo:
            texto_estado = "ESCANEO: INICIADO"
            color_estado = (0, 255, 0)
        else:
            texto_estado = "ESCANEO: PAUSADO"
            color_estado = (0, 0, 255)

        cv2.putText(
            cuadro,
            texto_estado,
            (360, 40),
            cv2.FONT_HERSHEY_DUPLEX,
            0.9,
            color_estado,
            2,
            cv2.LINE_AA,
        )

        # Diagnostico de la pose inicial, situado justo debajo de BODY DETECTED.
        if POSE_ACTIVADORA == 2 and diagnostico_pose2:
            color_diagnostico = (0, 255, 0) if pose_activadora_detectada else (0, 165, 255)
            cv2.putText(
                cuadro,
                f"POSE INICIAL: {diagnostico_pose2}",
                (20, 78),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color_diagnostico,
                2,
                cv2.LINE_AA,
            )

        # Estado del reconocedor de acciones:
        # rojo = sin pose valida; naranja = pose candidata en confirmacion;
        # amarillo = pose confirmada y publicada.
        if not self.detector_movimiento_activo:
            texto_accion = "INACTIVO"
            color_accion = (0, 0, 255)          # Rojo BGR
        elif self.accion_candidata is None:
            texto_accion = "NINGUNA"
            color_accion = (0, 0, 255)          # Rojo BGR
        elif not self.accion_candidata_confirmada:
            texto_accion = f"CANDIDATA: {self.accion_candidata}"
            color_accion = (0, 165, 255)        # Naranja BGR
        else:
            texto_accion = self.accion_candidata
            color_accion = (0, 255, 255)        # Amarillo BGR

        cv2.putText(
            cuadro,
            f"POSE DE ACCION: {texto_accion}",
            (20, 148),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color_accion,
            2,
            cv2.LINE_AA,
        )

        last_sent_text = self.ultima_accion_enviada if self.ultima_accion_enviada else "NINGUNA"
        cv2.putText(
            cuadro,
            f"ULTIMA POSE ENVIADA: {last_sent_text}",
            (20, 180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Panel reutilizable de retroalimentacion. Cada evaluador registrado
        # aporta sus criterios y mensajes; la interfaz no conoce la geometria
        # particular de ADELANTE ni de futuros gestos.
        if self.detector_movimiento_activo:
            if estado_comentarios_accion:
                lineas_comentarios = [(False, estado_comentarios_accion)]
                titulo_comentarios = "AJUSTE DE POSE"
            elif evaluacion_accion is not None:
                lineas_comentarios = evaluacion_accion.comentarios
                titulo_comentarios = (
                    f"{evaluacion_accion.nombre}: "
                    f"{evaluacion_accion.criterios_cumplidos}/{evaluacion_accion.total_criterios} criterios"
                )
            else:
                lineas_comentarios = [(False, "No se pudo evaluar la pose corporal.")]
                titulo_comentarios = "AJUSTE DE POSE"

            self.dibujar_panel_comentarios(cuadro, titulo_comentarios, lineas_comentarios)

        if self.inicio_mantener_pose is not None:
            tiempo_transcurrido = time.monotonic() - self.inicio_mantener_pose
            # El tiempo incluye las interrupciones breves toleradas.
            cv2.putText(
                cuadro,
                f"GESTURE: {tiempo_transcurrido:.1f}/{TIEMPO_MANTENER_POSE_ACTIVADORA:.1f}s",
                (20, 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        self.contador_cuadros += 1
        tiempo_transcurrido_fps = time.monotonic() - self.tiempo_inicio
        if tiempo_transcurrido_fps >= 1.0:
            self.cuadros_por_segundo = self.contador_cuadros / tiempo_transcurrido_fps
            self.contador_cuadros = 0
            self.tiempo_inicio = time.monotonic()

        cv2.putText(
            cuadro,
            f"FPS: {self.cuadros_por_segundo:.1f}",
            (20, 214),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )


    # -----------------------------------------------------
    # 7.10. PANEL DE DIAGNOSTICO VISUAL
    # -----------------------------------------------------
    def dibujar_panel_comentarios(self, cuadro, titulo, lineas_comentarios):
        """Dibuja el diagnostico inferior en una o dos columnas."""
        alto, ancho = cuadro.shape[:2]
        alto_linea = max(16, min(22, int(alto * 0.040)))
        escala_fuente = max(0.36, min(0.50, alto / 1000.0))
        columnas = 2 if len(lineas_comentarios) > 8 else 1
        filas = int(math.ceil(len(lineas_comentarios) / columnas))
        alto_panel = 34 + alto_linea * filas + 8
        inicio_panel = max(0, alto - alto_panel)

        # Fondo oscuro semitransparente para mantener legibles los comentarios.
        capa_superpuesta = cuadro.copy()
        cv2.rectangle(
            capa_superpuesta,
            (8, inicio_panel),
            (ancho - 8, alto - 8),
            (20, 20, 20),
            -1,
        )
        cv2.addWeighted(capa_superpuesta, 0.78, cuadro, 0.22, 0, cuadro)

        cv2.putText(
            cuadro,
            titulo,
            (18, inicio_panel + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            escala_fuente + 0.04,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        ancho_columna = (ancho - 36) / columnas
        maximo_caracteres = max(24, int((ancho_columna - 12) / (escala_fuente * 11.5)))
        for indice, (criterio_cumplido, mensaje) in enumerate(lineas_comentarios):
            columna = indice // filas if filas else 0
            fila = indice % filas if filas else 0
            prefijo = "[OK] " if criterio_cumplido else "[AJUSTAR] "
            color = (0, 220, 0) if criterio_cumplido else (0, 165, 255)
            texto = prefijo + mensaje
            if len(texto) > maximo_caracteres:
                texto = texto[:maximo_caracteres - 3] + "..."

            x = 18 + int(columna * ancho_columna)
            y = inicio_panel + 23 + alto_linea * (fila + 1)
            cv2.putText(
                cuadro,
                texto,
                (x, min(y, alto - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                escala_fuente,
                color,
                1,
                cv2.LINE_AA,
            )

    # =====================================================
    # 7.11. CICLO DE CAPTURA Y RECONOCIMIENTO
    # =====================================================
    def procesar_cuadro(self):
        if self.fallo_camara:
            return

        lectura_correcta, cuadro = self.camara.read()
        if not lectura_correcta:
            self.get_logger().error("Error al capturar imagen de la camara; se cerrara el nodo de forma segura.")
            self.fallo_camara = True
            self.cierre_solicitado = True
            self.temporizador.cancel()
            return

        # OpenCV entrega BGR; MediaPipe espera RGB.
        cuadro_rgb = cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB)
        imagen_mediapipe = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cuadro_rgb,
        )

        # Timestamp monotono en milisegundos para el modo VIDEO.
        marca_tiempo_ms = time.monotonic_ns() // 1_000_000
        if marca_tiempo_ms <= self.ultima_marca_tiempo_ms:
            marca_tiempo_ms = self.ultima_marca_tiempo_ms + 1
        self.ultima_marca_tiempo_ms = marca_tiempo_ms

        resultados = self.detector_pose.detect_for_video(imagen_mediapipe, marca_tiempo_ms)

        pose_actual = None
        pose_mundo_actual = None
        posicion_muneca_der = None
        posicion_muneca_izq = None

        if resultados.pose_landmarks and resultados.pose_world_landmarks:
            pose_actual = resultados.pose_landmarks[0]
            pose_mundo_actual = resultados.pose_world_landmarks[0]
            dibujar_esqueleto(cuadro, pose_actual)

        if pose_mundo_actual is not None:
            angulo_izq = calcular_angulo(
                pose_mundo_actual[11],
                pose_mundo_actual[13],
                pose_mundo_actual[15],
            )
            angulo_der = calcular_angulo(
                pose_mundo_actual[12],
                pose_mundo_actual[14],
                pose_mundo_actual[16],
            )

            if angulo_izq is not None:
                self.historial_angulo_izquierdo.append(angulo_izq)
            if angulo_der is not None:
                self.historial_angulo_derecho.append(angulo_der)

            posicion_muneca_der = obtener_posicion_muneca(
                pose_mundo_actual, lado="derecha"
            )
            posicion_muneca_izq = obtener_posicion_muneca(
                pose_mundo_actual, lado="izquierda"
            )

        pose_activadora_detectada = False
        diagnostico_pose2 = ""
        if pose_actual is not None and pose_mundo_actual is not None:
            if POSE_ACTIVADORA == 2:
                pose_activadora_detectada, diagnostico_pose2 = evaluar_pose_activadora_2(
                    pose_actual,
                    pose_mundo_actual,
                    cuadro.shape,
                )
            else:
                pose_activadora_detectada = es_pose_activadora(
                    pose_actual,
                    pose_mundo_actual,
                    cuadro.shape,
                )
        elif POSE_ACTIVADORA == 2:
            diagnostico_pose2 = "cuerpo no detectado"

        # Primero se actualiza el permiso. La pose activadora no se reutiliza
        # como orden de movimiento: se exige soltarla antes de analizar acciones.
        self.actualizar_estado_gesto(pose_activadora_detectada)

        # OMG se evalua por separado y antes de las acciones convencionales.
        # Si aparece, se suprime la evaluacion de acciones para evitar que la
        # postura especial termine interpretandose como SIGUEME.
        evaluacion_omg = None
        omg_detectada = False
        if (
            self.detector_movimiento_activo
            and not self.esperar_liberar_pose
            and pose_actual is not None
            and pose_mundo_actual is not None
        ):
            evaluacion_omg = evaluar_pose_omg(
                pose_actual,
                pose_mundo_actual,
                cuadro.shape,
            )
            omg_detectada = evaluacion_omg.detectada

        self.actualizar_estado_omg(omg_detectada)

        accion_detectada = None
        evaluacion_accion = None
        estado_comentarios_accion = ""

        if self.detector_movimiento_activo:
            if self.esperar_liberar_pose:
                estado_comentarios_accion = (
                    "Suelta la pose activadora para habilitar los gestos de movimiento."
                )
            elif omg_detectada or self.inicio_pose_omg is not None or self.pose_omg_confirmada:
                estado_comentarios_accion = (
                    "OMG detectada: easter egg visual; no se envia ninguna accion ROS."
                )
                # Se limpia cualquier candidato de movimiento pendiente sin
                # publicar nada ni modificar la ultima accion ya enviada.
                self.reiniciar_seguimiento_pose_accion()
            elif pose_actual is None or pose_mundo_actual is None:
                estado_comentarios_accion = (
                    "No se detecta el cuerpo; muestra hombros, codos y munecas."
                )
            elif EVALUADORES_POSES_ACCION:
                evaluacion_accion = evaluar_poses_accion(
                    pose_actual,
                    pose_mundo_actual,
                    cuadro.shape,
                )
                if evaluacion_accion is not None and evaluacion_accion.detectada:
                    accion_detectada = evaluacion_accion.nombre

        self.actualizar_pose_accion(accion_detectada)

        # La imagen solo se dibuja despues de confirmar OMG durante el tiempo
        # configurado; el rostro se localiza con landmarks faciales.
        if self.pose_omg_confirmada:
            self.dibujar_imagen_omg(cuadro, pose_actual)

        self.dibujar_interfaz(
            cuadro,
            pose_actual,
            pose_activadora_detectada,
            diagnostico_pose2,
            evaluacion_accion,
            estado_comentarios_accion,
        )

        cv2.imshow("MediaPipe - Pose Control ROS 2", cuadro)
        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord("p"):
            if pose_actual is not None and pose_mundo_actual is not None:
                imprimir_puntos_corporales(pose_actual, cuadro.shape)
                imprimir_angulos_brazos(pose_mundo_actual)
                print("\nMuñeca derecha respecto al hombro:")
                print(posicion_muneca_der)
                print("\nMuñeca izquierda respecto al hombro:")
                print(posicion_muneca_izq)
            else:
                print("No se detectó el cuerpo.")

        if tecla == ord("q") or tecla == 27:
            self.get_logger().info("Cierre solicitado con Q/ESC; se enviaran DETENTE y False.")
            self.cierre_solicitado = True
            self.temporizador.cancel()

    # =====================================================
    # 7.12. CIERRE SEGURO Y LIBERACION DE RECURSOS
    # =====================================================
    def _esperar_confirmaciones_publicador(self, publicador, etiqueta, tiempo_limite_segundos=0.75):
        """Espera ACKs DDS si esta API esta disponible en la version de rclpy."""
        metodo_espera = getattr(publicador, "wait_for_all_acked", None)
        if callable(metodo_espera):
            try:
                confirmado = metodo_espera(Duration(seconds=tiempo_limite_segundos))
                if not confirmado:
                    self.get_logger().warning(
                        f"Tiempo agotado esperando confirmacion DDS de {etiqueta}."
                    )
                return
            except Exception as error:
                self.get_logger().warning(
                    f"No se pudo esperar ACK de {etiqueta}: {error}. Se aplica espera breve."
                )
        # Fallback para versiones RCLPY que no expongan wait_for_all_acked.
        time.sleep(0.15)

    def cerrar_salidas_seguras(self):
        """Bloquea deteccion y publica DETENTE seguido de False antes de cerrar ROS."""
        if self.salidas_cerradas:
            return
        self.salidas_cerradas = True
        self.cierre_solicitado = True

        timer = getattr(self, "temporizador", None)
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

        self.reiniciar_seguimiento_pose_accion()
        estaba_activo = bool(getattr(self, "detector_movimiento_activo", False))
        self.detector_movimiento_activo = False

        try:
            # DETENTE es una orden explicita e idempotente para el nodo de navegacion.
            self.publicar_pose_accion("DETENTE", forzar=True, reproducir_aviso=False)
            self.get_logger().warning("Cierre seguro: publicado DETENTE en /action_pose.")
            self._esperar_confirmaciones_publicador(self.publicador_pose_accion, "/action_pose")

            # False queda como ultimo estado latched/transient-local de autorizacion.
            self.publicar_estado_control()
            self.get_logger().warning("Cierre seguro: publicado False en /pose_control.")
            self._esperar_confirmaciones_publicador(self.publicador_control_pose, "/pose_control")

            if estaba_activo:
                self.reproducir_aviso_estado(False)
        except Exception as error:
            try:
                self.get_logger().error(
                    f"No se pudieron publicar todos los mensajes de cierre seguro: {error}"
                )
            except Exception:
                pass

    def destroy_node(self):
        # Red de seguridad: el cierre normal pasa por cerrar_salidas_seguras() antes
        # de rclpy.shutdown(). Se vuelve a llamar aqui por idempotencia.
        try:
            if not self.salidas_cerradas and rclpy.ok(context=self.context):
                self.cerrar_salidas_seguras()
        except Exception as error:
            try:
                self.get_logger().error(f"Error durante cierre seguro: {error}")
            except Exception:
                pass

        timer = getattr(self, "temporizador", None)
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

        camera = getattr(self, "camara", None)
        if camera is not None:
            camera.release()

        detector = getattr(self, "detector_pose", None)
        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()
        return super().destroy_node()


# =====================================================
# 8. PUNTO DE ENTRADA
# =====================================================
def main(args=None):
    # Deshabilitamos el apagado automatico de rclpy ante SIGINT/SIGTERM.
    # Asi podemos enviar DETENTE y False antes de invalidar el contexto ROS.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)

    estado_senal = {"cierre_solicitado": False}

    def solicitar_cierre(_signum, _frame):
        estado_senal["cierre_solicitado"] = True

    previous_sigint = signal.signal(signal.SIGINT, solicitar_cierre)
    previous_sigterm = signal.signal(signal.SIGTERM, solicitar_cierre)

    node = None
    executor = None
    try:
        node = NodoControlPoses()
        executor = SingleThreadedExecutor()
        executor.add_node(node)

        while (
            rclpy.ok()
            and not estado_senal["cierre_solicitado"]
            and not node.cierre_solicitado
        ):
            executor.spin_once(timeout_sec=0.1)

    except KeyboardInterrupt:
        # Respaldo por si algun entorno convierte SIGINT en KeyboardInterrupt.
        pass
    except Exception as error:
        print(f"Error al ejecutar pose_control_node: {error}")
        raise
    finally:
        if node is not None:
            # Debe ocurrir antes de rclpy.shutdown().
            node.cerrar_salidas_seguras()
            if executor is not None:
                try:
                    executor.remove_node(node)
                except Exception:
                    pass
            node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
