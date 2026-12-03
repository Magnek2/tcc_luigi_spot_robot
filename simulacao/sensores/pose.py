"""Modelo de erro para uma pose planar estimada por IMU e odometria."""
import numpy as np


class PoseSimulada:
    def __init__(self, seed, ruido_pos, ruido_yaw, deriva_pos, deriva_yaw):
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, 5]))
        self.ruido = np.array([ruido_pos, ruido_pos, np.deg2rad(ruido_yaw)])
        self.deriva = np.array([deriva_pos, deriva_pos, np.deg2rad(deriva_yaw)])
        self.vies = np.zeros(3)
        self.erro = np.zeros(3)
        self.ultimo_t = None

    def medir(self, t, pos, yaw, microfones):
        # Atualiza os erros a 20 Hz. O passeio aleatório acumula entre atualizações.
        if self.ultimo_t is None or t - self.ultimo_t >= .05 - 1e-9:
            dt = 0.0 if self.ultimo_t is None else t - self.ultimo_t
            self.ultimo_t = t
            self.vies += self.rng.normal(size=3) * self.deriva * np.sqrt(dt)
            self.erro = self.vies + self.rng.normal(size=3) * self.ruido

        pos_estimada = pos + self.erro[:2]
        delta = self.erro[2]
        yaw_estimado = (yaw + delta + np.pi) % (2*np.pi) - np.pi
        c, s = np.cos(delta), np.sin(delta)
        rotacao = np.array([[c, -s], [s, c]])
        mics_estimados = microfones.copy()
        mics_estimados[:, :2] = (microfones[:, :2] - pos) @ rotacao.T + pos_estimada
        return pos_estimada, yaw_estimado, mics_estimados
