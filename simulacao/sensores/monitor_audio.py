"""Escuta dos microfones virtuais, com volume espacial e relogio de audio continuo.

O relogio sonoro e de tempo real; em simulacoes lentas ele pode divergir de data.time.
A pose vem da simulacao. Nenhuma amostra e normalizada separadamente por bloco.
"""
from threading import Lock
import numpy as np
from scipy.signal import sosfilt


class MonitorAudio:
    def __init__(self, capturar_bruto, sos, volume=0.5):
        if not np.isfinite(volume) or not 0 <= volume <= 1:
            raise ValueError('Volume deve estar entre 0 e 1')
        self._capturar = capturar_bruto
        self.sos = np.asarray(sos).copy()
        self.volume = float(volume)
        self.fs = 48000
        self._zi = np.zeros((len(self.sos), 4, 2))
        self._amostras = 0
        self._pose = (np.zeros(2), 0.0)
        self._lock = Lock()
        self.stream = None
        self.erro = None
        self.faltas_buffer = 0

    def atualizar(self, pos_xy, yaw):
        with self._lock:
            self._pose = (np.asarray(pos_xy, dtype=float).copy(), float(yaw))

    def renderizar(self, frames):
        with self._lock:
            pos, yaw = self._pose
        bruto = self._capturar(self._amostras / self.fs, pos, yaw, frames)
        canais, self._zi = sosfilt(self.sos, bruto, axis=1, zi=self._zi)
        # MIC_LOCAIS: frente E, frente D, tras E, tras D.
        stereo = np.column_stack((np.mean(canais[[0, 2]], axis=0),
                                  np.mean(canais[[1, 3]], axis=0)))
        # Fade inicial e limitador suave; o ganho permanece fixo entre blocos.
        fade = np.minimum((self._amostras + np.arange(frames)) / (self.fs * .04), 1.0)
        saida = np.tanh(self.volume * stereo) * fade[:, None]
        self._amostras += frames
        if not np.all(np.isfinite(saida)):
            raise FloatingPointError('Amostras de escuta nao finitas')
        return saida.astype(np.float32)

    def _callback(self, outdata, frames, time_info, status):
        if status.output_underflow:
            self.faltas_buffer += 1
        if self.erro is not None:
            outdata.fill(0)
            return
        try:
            outdata[:] = self.renderizar(frames)
        except Exception as exc:
            outdata.fill(0)
            self.erro = str(exc)

    def __enter__(self):
        import sounddevice as sd
        self.stream = sd.OutputStream(samplerate=self.fs, channels=2,
                                      dtype='float32', blocksize=1024,
                                      latency='high', callback=self._callback)
        try:
            self.stream.start()
        except Exception:
            self.stream.close()
            self.stream = None
            raise
        return self

    def __exit__(self, *args):
        if self.stream is not None:
            try:
                self.stream.stop()
            finally:
                self.stream.close()
                self.stream = None
