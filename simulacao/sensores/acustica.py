"""Modelo 2D parametrizado de reflexões, espalhamento e ruído próprio."""
import numpy as np

from .percepcao import FS, PropagacaoAcusticaMultipla
from .audio_base import C


class PropagacaoAmbiente(PropagacaoAcusticaMultipla):
    def __init__(self, fontes, seed, reflexao, sombra, ego):
        super().__init__(fontes, seed=seed)
        self.reflexao, self.sombra, self.ego = reflexao, sombra, ego
        self.rng_ego = np.random.default_rng(None if seed is None else seed + 1)
        # Sala retangular aberta no modelo mecânico, com paredes virtuais em metros.
        self.paredes = ((0, -3.), (0, 6.), (1, -4.), (1, 4.))
        self.caminhos = []
        for fonte in fontes:
            self.caminhos.append((fonte, fonte.xy.copy(), 1.0, True))
            if reflexao:
                for eixo, parede in self.paredes:
                    imagem = fonte.xy.copy()
                    imagem[eixo] = 2 * parede - imagem[eixo]
                    self.caminhos.append((fonte, imagem, reflexao, False))

    def vincular(self, model, data):
        self.data = data
        self.juntas = model.actuator_trnid[:, 0].copy()
        self.dofs = model.jnt_dofadr[self.juntas].copy()
        self.frequencias = np.linspace(135., 305., len(self.juntas))
        self.amplitude_anterior = np.zeros(len(self.juntas))

    @staticmethod
    def sinal(fonte, tempos, dist):
        # Igual ao atraso fracionário do modelo de campo livre.
        indices = np.mod((tempos - dist / C) * FS, len(fonte.audio))
        inteiros = indices.astype(np.int64)
        frac = indices - inteiros
        return ((1-frac)*fonte.audio[inteiros] +
                frac*fonte.audio[(inteiros+1) % len(fonte.audio)]) / max(dist, .5)

    def capturar_bruto(self, t, pos_xy, yaw, n_amostras, microfones_mundo=None):
        mics = np.asarray(microfones_mundo, dtype=float)
        if mics.shape != (4, 3) or not np.all(np.isfinite(mics)):
            raise ValueError('Esperadas posições finitas dos quatro microfones')
        tempos = t + np.arange(n_amostras) / FS
        xy = mics[:, :2]
        centro = xy.mean(axis=0)
        canais = np.zeros((4, n_amostras))
        for fonte, origem, ganho, direto in self.caminhos:
            chegada = origem - centro
            lado = (xy-centro) @ chegada / max(np.linalg.norm(chegada), 1e-9)
            sombra = self.sombra * np.clip(-lado / .14, 0, 1) if direto else np.zeros(4)
            for i, mic in enumerate(xy):
                d = float(np.linalg.norm(origem - mic))
                direta = self.sinal(fonte, tempos, d)
                contrib = (1-sombra[i])*direta
                if sombra[i]:
                    contrib += .45*sombra[i]*self.sinal(fonte, tempos, d+.22)
                canais[i] += ganho * fonte.ganho * contrib
        canais += self.rng.normal(0, self.ruido, canais.shape)
        if self.ego:
            velocidade = np.abs(self.data.qvel[self.dofs])
            torque = np.abs(self.data.actuator_force)
            carga = np.clip(.2*velocidade + .012*torque, 0, 1)
            transicao = np.linspace(0, 1, n_amostras)
            amplitude = self.amplitude_anterior[:, None] + (
                carga - self.amplitude_anterior)[:, None] * transicao
            self.amplitude_anterior = carga
            fase = 2*np.pi*self.frequencias[:, None]*tempos
            ruido = self.rng_ego.normal(size=fase.shape)
            emitido = amplitude * (np.sin(fase) + .28*np.sin(5*fase) + .30*ruido)
            distancia = np.linalg.norm(mics[:, None, :] - self.data.xanchor[self.juntas], axis=2)
            canais += self.ego * ((1 / (1 + 3*distancia)) @ emitido) / np.sqrt(len(self.juntas))
        return canais
