#!/usr/bin/env python3
"""Nodo ROS 2 para ejecutar movimientos a partir de las poses reconocidas.

Suscripciones:
  /pose_control (std_msgs/Bool): True habilita el movimiento; False lo deshabilita.
  /action_pose  (std_msgs/String): ADELANTE, DETENTE, RETROCEDE,
                                  GIRO_DERECHA, GIRO_IZQUIERDA o SIGUEME.

Publicación:
  /cmd_vel (geometry_msgs/Twist): comandos de velocidad para la base diferencial.

Comportamiento:
  - ADELANTE y RETROCEDE mantienen velocidad hasta recibir otra orden.
  - DETENTE cancela cualquier movimiento inmediatamente.
  - GIRO_DERECHA y GIRO_IZQUIERDA giran en el sitio durante el tiempo
    calculado para alcanzar el ángulo configurado; después se detienen.
  - SIGUEME está definido como función, pero todavía no genera movimiento.
  - Cualquier orden desconocida detiene el robot (comportamiento seguro).
"""

import math
import signal
import time
from typing import Optional

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile,
    ReliabilityPolicy,
    DurabilityPolicy,
    HistoryPolicy,
)
from rclpy.signals import SignalHandlerOptions

from std_msgs.msg import Bool, String
from geometry_msgs.msg import Twist


# ============================================================
# CONFIGURACIÓN GENERAL
# ============================================================

# Tópicos ROS 2.
TOPICO_CONTROL_POSE = "/pose_control"
TOPICO_ACCION_POSE = "/action_pose"
TOPICO_VELOCIDAD = "/cmd_vel"

# ============================================================
# CONFIGURACIÓN DE VELOCIDADES
# ============================================================

# Velocidad lineal utilizada tanto para ADELANTE como para RETROCEDE.
# Unidad: metros por segundo (m/s).
VELOCIDAD_LINEAL_MPS = 0.50

# Magnitud de la velocidad angular utilizada para ambos giros.
# Unidad: radianes por segundo (rad/s).
# Convención ROS: +Z gira a la izquierda y -Z gira a la derecha.
VELOCIDAD_ANGULAR_RAD_S = 0.50

# ============================================================
# CONFIGURACIÓN DE LOS GIROS
# ============================================================

# Ángulo objetivo de los giros. Por defecto, 90 grados.
ANGULO_GIRO_GRADOS = 90.0

# Duración fija opcional del giro, en segundos.
# None = calcular el tiempo usando ANGULO_GIRO_GRADOS y
# VELOCIDAD_ANGULAR_RAD_S.
# Para controlar el giro directamente por tiempo, por ejemplo, usar 3.0.
TIEMPO_GIRO_S: Optional[float] = None

# Protección para evitar que una configuración incorrecta mantenga un giro
# durante demasiado tiempo. Aumentar este límite si se configura un giro más
# largo o una velocidad angular mucho menor.
DURACION_MAXIMA_GIRO_S = 30.0

# ============================================================
# CONFIGURACIÓN DE PUBLICACIÓN Y SEGURIDAD
# ============================================================

# Frecuencia con la que se refresca /cmd_vel mientras hay movimiento.
FRECUENCIA_CMD_VEL_HZ = 20.0

# Mensajes de velocidad cero enviados durante el cierre.
REPETICIONES_PARADA_CIERRE = 5

# Pausa entre los mensajes de parada al cerrar (segundos).
ESPERA_ENTRE_PARADAS_S = 0.03

# QoS de estado: coincide con pose_control.py.
# Es necesario TRANSIENT_LOCAL para recibir el último estado publicado.
QOS_ESTADO_POSES = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

# QoS de comandos de velocidad.
QOS_VELOCIDAD = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=10,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.VOLATILE,
)

# Compatibilidad opcional con nombres anteriores. El nodo de poses actual
# debe publicar los nombres en español indicados arriba.
ALIAS_ACCIONES = {
    "STOP": "DETENTE",
    "GIRAR_DERECHA": "GIRO_DERECHA",
    "GIRAR_IZQUIERDA": "GIRO_IZQUIERDA",
}


# ============================================================
# VALIDACIÓN DE CONFIGURACIÓN
# ============================================================

def validar_configuracion() -> float:
    """Valida parámetros y devuelve la duración configurada de cada giro."""

    if VELOCIDAD_LINEAL_MPS <= 0.0:
        raise ValueError("VELOCIDAD_LINEAL_MPS debe ser mayor que cero.")

    if VELOCIDAD_ANGULAR_RAD_S <= 0.0:
        raise ValueError("VELOCIDAD_ANGULAR_RAD_S debe ser mayor que cero.")

    if FRECUENCIA_CMD_VEL_HZ <= 0.0:
        raise ValueError("FRECUENCIA_CMD_VEL_HZ debe ser mayor que cero.")

    if ANGULO_GIRO_GRADOS <= 0.0:
        raise ValueError("ANGULO_GIRO_GRADOS debe ser mayor que cero.")

    if DURACION_MAXIMA_GIRO_S <= 0.0:
        raise ValueError("DURACION_MAXIMA_GIRO_S debe ser mayor que cero.")

    if TIEMPO_GIRO_S is None:
        duracion = math.radians(ANGULO_GIRO_GRADOS) / VELOCIDAD_ANGULAR_RAD_S
    else:
        if TIEMPO_GIRO_S <= 0.0:
            raise ValueError("TIEMPO_GIRO_S debe ser mayor que cero o None.")
        duracion = TIEMPO_GIRO_S

    if duracion > DURACION_MAXIMA_GIRO_S:
        raise ValueError(
            f"El giro necesita {duracion:.2f} s, pero supera el límite de "
            f"{DURACION_MAXIMA_GIRO_S:.2f} s. Aumenta DURACION_MAXIMA_GIRO_S "
            "o revisa la velocidad/ángulo configurados."
        )

    return duracion


# ============================================================
# NODO DE CONTROL DE MOVIMIENTO
# ============================================================

class ControlMovimientoNode(Node):
    def __init__(self) -> None:
        super().__init__("control_movimiento_node")

        self.duracion_giro_s = validar_configuracion()

        # ----------------------------------------------------
        # Publisher
        # ----------------------------------------------------
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            TOPICO_VELOCIDAD,
            QOS_VELOCIDAD,
        )

        # ----------------------------------------------------
        # Estado interno
        # ----------------------------------------------------
        self.navegacion_habilitada = False
        self.accion_actual = "DETENTE"
        self.fin_giro_monotonic: Optional[float] = None
        self.velocidad_giro_actual = 0.0
        self.cierre_iniciado = False

        # Interbloqueo de arranque: antes de aceptar una autorización TRUE,
        # este nodo debe haber observado los estados seguros iniciales:
        # /pose_control=False y /action_pose=DETENTE.
        self.observo_control_inicial_falso = False
        self.observo_detente_inicial = False

        # ----------------------------------------------------
        # Subscribers
        # ----------------------------------------------------
        self.pose_control_sub = self.create_subscription(
            Bool,
            TOPICO_CONTROL_POSE,
            self.callback_control_pose,
            QOS_ESTADO_POSES,
        )

        self.action_pose_sub = self.create_subscription(
            String,
            TOPICO_ACCION_POSE,
            self.callback_accion_pose,
            QOS_ESTADO_POSES,
        )

        # Reloj monotónico para que los giros por tiempo no dependan de
        # /clock ni de que Gazebo esté utilizando tiempo simulado.
        reloj_estable = Clock(clock_type=ClockType.STEADY_TIME)
        self.timer_cmd = self.create_timer(
            1.0 / FRECUENCIA_CMD_VEL_HZ,
            self.actualizar_movimiento,
            clock=reloj_estable,
        )

        # Estado seguro inmediato al iniciar.
        self.publicar_velocidad_cero()

        # ----------------------------------------------------
        # Información de inicio
        # ----------------------------------------------------
        self.get_logger().info("Nodo de control de movimiento iniciado.")
        self.get_logger().info(
            f"Suscripciones: {TOPICO_CONTROL_POSE} (Bool), "
            f"{TOPICO_ACCION_POSE} (String)"
        )
        self.get_logger().info(
            f"Publicación: {TOPICO_VELOCIDAD} (geometry_msgs/Twist)"
        )
        self.get_logger().info(
            f"Velocidad lineal: {VELOCIDAD_LINEAL_MPS:.2f} m/s "
            "(ADELANTE y RETROCEDE)."
        )
        self.get_logger().info(
            f"Velocidad angular: {VELOCIDAD_ANGULAR_RAD_S:.2f} rad/s "
            f"({math.degrees(VELOCIDAD_ANGULAR_RAD_S):.1f} °/s)."
        )
        if TIEMPO_GIRO_S is None:
            self.get_logger().info(
                f"Giros configurados: {ANGULO_GIRO_GRADOS:.1f}° en "
                f"{self.duracion_giro_s:.2f} s aproximadamente."
            )
        else:
            self.get_logger().info(
                f"Giros configurados por tiempo: {self.duracion_giro_s:.2f} s. "
                f"El ángulo {ANGULO_GIRO_GRADOS:.1f}° no se utiliza."
            )
        self.get_logger().info(
            "Interbloqueo de seguridad: esperando /pose_control=False y "
            "/action_pose=DETENTE antes de aceptar la habilitación."
        )

    # ========================================================
    # FUNCIONES AUXILIARES DE VELOCIDAD
    # ========================================================

    @staticmethod
    def crear_twist(velocidad_lineal: float, velocidad_angular: float) -> Twist:
        mensaje = Twist()
        mensaje.linear.x = float(velocidad_lineal)
        mensaje.angular.z = float(velocidad_angular)
        return mensaje

    def publicar_velocidad_cero(self) -> None:
        self.cmd_vel_pub.publish(self.crear_twist(0.0, 0.0))

    def detener_movimiento(self, motivo: str = "") -> None:
        """Cancela cualquier orden activa y publica velocidad cero."""
        self.accion_actual = "DETENTE"
        self.fin_giro_monotonic = None
        self.velocidad_giro_actual = 0.0
        self.publicar_velocidad_cero()

        if motivo:
            self.get_logger().info(f"DETENTE: {motivo}")

    # ========================================================
    # CALLBACKS DE ROS 2
    # ========================================================

    def callback_control_pose(self, mensaje: Bool) -> None:
        habilitado = bool(mensaje.data)
        self.get_logger().info(
            f"Recibido {TOPICO_CONTROL_POSE}: {habilitado}"
        )

        if not habilitado:
            self.observo_control_inicial_falso = True
            self.navegacion_habilitada = False
            self.detener_movimiento(
                "control de poses deshabilitado; robot detenido."
            )
            self.get_logger().warning(
                f"Movimiento DESHABILITADO. Publicando cero en {TOPICO_VELOCIDAD}."
            )
            return

        # No aceptar un TRUE retenido si todavía no se han observado ambos
        # estados seguros. El usuario deberá deshabilitar y habilitar otra vez.
        if not (
            self.observo_control_inicial_falso
            and self.observo_detente_inicial
        ):
            self.navegacion_habilitada = False
            self.detener_movimiento()
            self.get_logger().warning(
                "Se recibió TRUE, pero el interbloqueo de arranque no está "
                "satisfecho. Ignorando autorización; deshabilita y vuelve "
                "a habilitar el detector de poses."
            )
            return

        self.navegacion_habilitada = True
        self.detener_movimiento()
        self.get_logger().info(
            "Movimiento HABILITADO. Esperando una nueva orden de pose; "
            "el robot permanece detenido."
        )

    def callback_accion_pose(self, mensaje: String) -> None:
        accion_recibida = mensaje.data.strip().upper()
        accion = ALIAS_ACCIONES.get(accion_recibida, accion_recibida)
        self.get_logger().info(
            f"Recibido {TOPICO_ACCION_POSE}: '{accion_recibida}'"
        )

        # DETENTE también sirve para completar el interbloqueo de arranque.
        if accion == "DETENTE":
            self.observo_detente_inicial = True
            self.detener_movimiento("orden recibida desde /action_pose.")
            return

        if not self.navegacion_habilitada:
            self.detener_movimiento()
            self.get_logger().warning(
                f"Se ignora '{accion}': {TOPICO_CONTROL_POSE} no está en TRUE. "
                "El robot permanece detenido."
            )
            return

        # ----------------------------------------------------
        # Distribución de acciones
        # ----------------------------------------------------
        if accion == "ADELANTE":
            self.ejecutar_adelante()
        elif accion == "RETROCEDE":
            self.ejecutar_retrocede()
        elif accion == "GIRO_DERECHA":
            self.ejecutar_giro_derecha()
        elif accion == "GIRO_IZQUIERDA":
            self.ejecutar_giro_izquierda()
        elif accion == "SIGUEME":
            self.ejecutar_sigueme()
        else:
            self.detener_movimiento()
            self.get_logger().error(
                f"Acción desconocida '{accion}'. Parada de seguridad: "
                f"{TOPICO_VELOCIDAD} = 0."
            )

    # ========================================================
    # FUNCIONES DE MOVIMIENTO
    # ========================================================

    def ejecutar_adelante(self) -> None:
        """Avanza continuamente hasta recibir otra acción."""
        self.accion_actual = "ADELANTE"
        self.fin_giro_monotonic = None
        self.velocidad_giro_actual = 0.0
        self.get_logger().info(
            f"ADELANTE: velocidad lineal = {VELOCIDAD_LINEAL_MPS:.2f} m/s."
        )
        self.publicar_velocidad_actual()

    def ejecutar_retrocede(self) -> None:
        """Retrocede continuamente hasta recibir otra acción."""
        self.accion_actual = "RETROCEDE"
        self.fin_giro_monotonic = None
        self.velocidad_giro_actual = 0.0
        self.get_logger().info(
            f"RETROCEDE: velocidad lineal = {-VELOCIDAD_LINEAL_MPS:.2f} m/s."
        )
        self.publicar_velocidad_actual()

    def iniciar_giro(self, direccion: str) -> None:
        """Inicia un giro en el sitio y programa su parada por tiempo."""
        if direccion == "DERECHA":
            self.accion_actual = "GIRO_DERECHA"
            # En ROS, velocidad angular negativa alrededor de Z = derecha.
            self.velocidad_giro_actual = -VELOCIDAD_ANGULAR_RAD_S
        elif direccion == "IZQUIERDA":
            self.accion_actual = "GIRO_IZQUIERDA"
            # En ROS, velocidad angular positiva alrededor de Z = izquierda.
            self.velocidad_giro_actual = VELOCIDAD_ANGULAR_RAD_S
        else:
            self.detener_movimiento("dirección de giro no válida.")
            return

        self.fin_giro_monotonic = time.monotonic() + self.duracion_giro_s
        self.get_logger().info(
            f"{self.accion_actual}: girando en el sitio a "
            f"{self.velocidad_giro_actual:+.2f} rad/s durante "
            f"{self.duracion_giro_s:.2f} s."
        )
        self.publicar_velocidad_actual()

    def ejecutar_giro_derecha(self) -> None:
        """Gira a la derecha el ángulo/tiempo configurado."""
        self.iniciar_giro("DERECHA")

    def ejecutar_giro_izquierda(self) -> None:
        """Gira a la izquierda el ángulo/tiempo configurado."""
        self.iniciar_giro("IZQUIERDA")

    def ejecutar_sigueme(self) -> None:
        """Función reservada para SIGUEME; todavía no genera movimiento."""
        self.accion_actual = "SIGUEME"
        self.fin_giro_monotonic = None
        self.velocidad_giro_actual = 0.0
        self.publicar_velocidad_cero()
        self.get_logger().info(
            "SIGUEME reconocido. La función está definida, pero todavía "
            "no tiene comportamiento de movimiento."
        )

    # ========================================================
    # PUBLICACIÓN PERIÓDICA DE VELOCIDAD
    # ========================================================

    def publicar_velocidad_actual(self) -> None:
        """Publica el Twist correspondiente a la acción activa."""
        if not self.navegacion_habilitada:
            self.publicar_velocidad_cero()
            return

        if self.accion_actual == "ADELANTE":
            comando = self.crear_twist(VELOCIDAD_LINEAL_MPS, 0.0)
        elif self.accion_actual == "RETROCEDE":
            comando = self.crear_twist(-VELOCIDAD_LINEAL_MPS, 0.0)
        elif self.accion_actual in ("GIRO_DERECHA", "GIRO_IZQUIERDA"):
            comando = self.crear_twist(0.0, self.velocidad_giro_actual)
        else:
            comando = self.crear_twist(0.0, 0.0)

        self.cmd_vel_pub.publish(comando)

    def actualizar_movimiento(self) -> None:
        """Refresca cmd_vel y finaliza automáticamente los giros temporizados."""
        if self.cierre_iniciado or not self.navegacion_habilitada:
            self.publicar_velocidad_cero()
            return

        if self.fin_giro_monotonic is not None:
            if time.monotonic() >= self.fin_giro_monotonic:
                accion_finalizada = self.accion_actual
                self.detener_movimiento(
                    f"{accion_finalizada} completado; fin del giro temporizado."
                )
                return

        self.publicar_velocidad_actual()

    # ========================================================
    # CIERRE SEGURO
    # ========================================================

    def safe_shutdown(self, razon: str = "cierre del nodo") -> None:
        if self.cierre_iniciado:
            return

        self.cierre_iniciado = True
        self.navegacion_habilitada = False
        self.accion_actual = "DETENTE"
        self.fin_giro_monotonic = None
        self.velocidad_giro_actual = 0.0

        self.get_logger().warning(
            f"{razon}: forzando velocidad cero en {TOPICO_VELOCIDAD}."
        )

        if self.timer_cmd is not None:
            self.timer_cmd.cancel()

        # Varias publicaciones dan al controlador de la base más de una
        # oportunidad para recibir la orden de parada antes de salir.
        for _ in range(REPETICIONES_PARADA_CIERRE):
            try:
                self.publicar_velocidad_cero()
                time.sleep(ESPERA_ENTRE_PARADAS_S)
            except Exception as error:
                self.get_logger().error(
                    f"No se pudo publicar la parada durante el cierre: {error}"
                )
                break

        self.get_logger().warning(
            f"Parada de cierre enviada: {TOPICO_VELOCIDAD} "
            "linear.x=0.00 m/s, angular.z=0.00 rad/s."
        )

    def destroy_node(self):
        self.safe_shutdown("destroy_node")
        return super().destroy_node()


# ============================================================
# PUNTO DE ENTRADA
# ============================================================

def main(args: Optional[list] = None) -> None:
    # Desactivar el manejador predeterminado para publicar cero velocidad
    # antes de cerrar el contexto ROS al recibir Ctrl+C o SIGTERM.
    rclpy.init(
        args=args,
        signal_handler_options=SignalHandlerOptions.NO,
    )

    nodo = None

    def manejar_senal(signum, _frame) -> None:
        if nodo is not None:
            nombre_senal = signal.Signals(signum).name
            nodo.safe_shutdown(f"Señal recibida: {nombre_senal}")
        if rclpy.ok():
            rclpy.shutdown()

    senal_anterior_sigint = signal.getsignal(signal.SIGINT)
    senal_anterior_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, manejar_senal)
    signal.signal(signal.SIGTERM, manejar_senal)

    try:
        nodo = ControlMovimientoNode()
        rclpy.spin(nodo)
    except KeyboardInterrupt:
        if nodo is not None:
            nodo.safe_shutdown("KeyboardInterrupt")
    except Exception as error:
        if nodo is not None:
            nodo.get_logger().fatal(f"Error en el nodo: {error}")
        else:
            print(f"No se pudo iniciar control_movimiento_node: {error}")
        raise
    finally:
        if nodo is not None:
            nodo.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        signal.signal(signal.SIGINT, senal_anterior_sigint)
        signal.signal(signal.SIGTERM, senal_anterior_sigterm)


if __name__ == "__main__":
    main()
