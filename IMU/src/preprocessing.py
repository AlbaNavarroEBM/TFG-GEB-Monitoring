import numpy as np
from src.general_functions import Filters
from ahrs.filters import Madgwick
from ahrs.common.orientation import q2R
from scipy.spatial.transform import Rotation


class PreprocessingIMU():
    """
    Paso 1: Preprocesado simplificado.
    run() solo hace filtrado Butterworth y derivadas.
    Los métodos compute_orientation_madgwick y compute_acc_dynamic
    se han movido a ComputeMetrics, pero se mantienen aquí también
    por compatibilidad en caso de uso directo.
    """

    def __init__(self, fs=50, nyquist_factor=0.5):
        self.fs = fs
        self.nyquist_factor = nyquist_factor

    def run(self, acc, gyr,
            pre_cutoff=10, pre_order=2,
            der_cutoff=0.1, der_order=2):
        """
        Filtra acc y gyr con Butterworth y calcula sus derivadas filtradas.
        Ya NO calcula orientación, acc_dynamic ni normas (se hace en ComputeMetrics
        solo sobre los segmentos de bout/lap necesarios).

        Returns
        -------
        dict con claves:
            acc_filt      : (N,3) aceleración filtrada (frame sensor)
            acc_filt_der  : (N,3) derivada de acc_filt
            gyr_filt      : (N,3) giroscopio filtrado
            gyr_filt_der  : (N,3) derivada de gyr_filt
        """
        acc_filt = np.zeros_like(acc)
        gyr_filt = np.zeros_like(gyr)

        for i in range(3):
            acc_filt[:, i] = Filters.filter_butterworth(
                signal=acc[:, i],
                fs=self.fs,
                cuttoff_frequency=pre_cutoff,
                filter_order=pre_order,
                nyquist_factor=self.nyquist_factor,
                filter_type="low"
            )
            gyr_filt[:, i] = Filters.filter_butterworth(
                signal=gyr[:, i],
                fs=self.fs,
                cuttoff_frequency=pre_cutoff,
                filter_order=pre_order,
                nyquist_factor=self.nyquist_factor,
                filter_type="low"
            )

        acc_der = self.derivate_signal_filtered(
            acc_filt, self.fs, cutoff=der_cutoff, order=der_order
        )
        gyr_der = self.derivate_signal_filtered(
            gyr_filt, self.fs, cutoff=der_cutoff, order=der_order
        )

        return {
            "acc_filt"     : acc_filt,
            "acc_filt_der" : acc_der,
            "gyr_filt"     : gyr_filt,
            "gyr_filt_der" : gyr_der,
        }

    # ── Métodos de orientación (disponibles para uso directo si se necesitan) ──

    def compute_orientation_madgwick(self, acc, gyr, fs=None):
        """
        Estima la orientación con el filtro Madgwick.
        Se puede llamar directamente sobre cualquier segmento.

        Parameters
        ----------
        acc : (N,3) aceleración filtrada en unidades SI (m/s²)
        gyr : (N,3) giroscopio filtrado en deg/s
        fs  : frecuencia de muestreo (usa self.fs si no se pasa)

        Returns
        -------
        orientation  : (N,4) quaternions [w, x, y, z]
        euler_angles : (N,3) ángulos de Euler en grados [roll, pitch, yaw]
        """
        fs = fs or self.fs
        gyr_rad = np.deg2rad(gyr)
        madgwick = Madgwick(frequency=fs)
        N = acc.shape[0]
        orientation = np.zeros((N, 4), dtype=float)
        euler_angles = np.zeros((N, 3), dtype=float)
        q = np.array([1.0, 0.0, 0.0, 0.0])
        for i in range(N):
            q = madgwick.updateIMU(q, gyr=gyr_rad[i], acc=acc[i])
            orientation[i] = q
            r = Rotation.from_quat([q[1], q[2], q[3], q[0]])
            euler_angles[i] = r.as_euler('xyz', degrees=True)
        return orientation, euler_angles

    def compute_acc_dynamic(self, acc, orientation, g_vector):
        """
        Rota la aceleración del sensor al frame global y resta la gravedad.

        Parameters
        ----------
        acc         : (N,3) aceleración filtrada (frame sensor)
        orientation : (N,4) quaternions del filtro Madgwick
        g_vector    : (3,) vector de gravedad en el frame global (ej. [9.81,0,0])

        Returns
        -------
        acc_dynamic : (N,3) aceleración dinámica en frame global (sin gravedad)
        """
        N = acc.shape[0]
        g = np.asarray(g_vector, dtype=float)
        acc_global = np.zeros_like(acc)
        orientation = orientation.astype(np.float64)
        for i in range(N):
            R = q2R(orientation[i])
            acc_global[i] = R @ acc[i]
        acc_dynamic = acc_global - g
        return acc_dynamic

    def derivate_signal_filtered(self, signal, fs, cutoff=0.1, order=2):
        """Filtra la señal y calcula la derivada con np.gradient."""
        filtered_signal = Filters.filter_butterworth(
            signal,
            fs,
            cuttoff_frequency=cutoff,
            filter_order=order,
            nyquist_factor=self.nyquist_factor,
            filter_type="low"
        )
        return np.gradient(filtered_signal, axis=0)