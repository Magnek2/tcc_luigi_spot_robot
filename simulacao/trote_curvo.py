"""Controle simultâneo de avanço e rotação no trote."""
import numpy as np

from . import executar as sim

CRAWL_ENTRADA = np.deg2rad(45)
CRAWL_SAIDA = np.deg2rad(40)


class ControladorCurvas(sim.ControladorPassos):
    erro_direcao = 0.0

    def ajustar_navegacao(self, modo, erro):
        self.erro_direcao = erro
        if modo in ('SEM_SINAL', 'CHEGOU'):
            return modo
        limite = CRAWL_SAIDA if self.modo == 'GIRAR' else CRAWL_ENTRADA
        return 'GIRAR' if abs(erro) > limite else 'ANDAR'

    def iniciar(self, modo, t, sentido=1.0):
        super().iniciar(modo, t, sentido)
        self.inicio_arco = 0.0
        self.pos_arco = self.origem.copy()
        self.yaw_arco = self.yaw_inicio
        self.vel_angular = 0.0
        self.indice_arco = -1

    def pose_marcha(self, tau):
        pos_reta, _ = super().pose_marcha(tau)
        inicio_reta, _ = super().pose_marcha(self.inicio_arco)
        distancia = np.linalg.norm(pos_reta[:2] - inicio_reta[:2])
        delta = self.vel_angular * (tau - self.inicio_arco)
        rumo_medio = self.yaw_arco + delta / 2
        pos = self.pos_arco.copy()
        pos[:2] += distancia * np.sinc(delta / (2 * np.pi)) * np.array(
            [np.cos(rumo_medio), np.sin(rumo_medio)]
        )
        return pos, self.yaw_arco + delta

    def passo_marcha(self, t):
        tau = t - self.inicio
        indice = int(tau / sim.base.MARCHA_PASSO)
        if indice != self.indice_arco:
            self.pos_arco, self.yaw_arco = self.pose_marcha(tau)
            self.inicio_arco = tau
            self.indice_arco = indice
            erro = self.erro_direcao if np.isfinite(self.erro_direcao) else 0.0
            yaw_real = sim.base.yaw_atual(self.data, self.base_id)
            erro_planejado = sim.wrap(yaw_real + erro - self.yaw_arco)
            self.vel_angular = float(np.clip(1.25 * erro_planejado, -.23, .23))
        return super().passo_marcha(t)
