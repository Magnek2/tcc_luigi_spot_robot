"""Controle de marcha e adaptação das patas ao relevo."""
import numpy as np

from . import executar as sim
from .trote_curvo import ControladorCurvas


class ControladorTerreno(ControladorCurvas):
    def __init__(self, model, data, ik, base_id, relevo, *, trote_curvo=True):
        super().__init__(model, data, ik, base_id)
        self.relevo = relevo
        self.trote_curvo = trote_curvo
        self.direcao_desejada = None
        self.direcao_marcha = None
        self.acelerar_marcha = False
        extensao = model.hfield_size[model.hfield('relevo').id, :2]
        self.min_x, self.min_y = model.geom('terreno').pos[:2] - extensao
        ny, nx = relevo.shape
        self.passo_x, self.passo_y = 2 * extensao / (nx - 1, ny - 1)

    def altura_solo(self, x, y):
        i = (x - self.min_x) / self.passo_x
        j = (y - self.min_y) / self.passo_y
        ny, nx = self.relevo.shape
        if not (0 <= i < nx - 1 and 0 <= j < ny - 1):
            return -.02
        col, lin = int(i), int(j)
        u, v = i - col, j - lin
        a, b = self.relevo[lin, col:col + 2]
        c, d = self.relevo[lin + 1, col:col + 2]
        return (1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * c + u * d)

    def comando_ik(self, objetivos, base_des, yaw_des, vel_ctrl, filtro=None):
        ajustados = {perna: alvo.copy() for perna, alvo in objetivos.items()}
        for alvo in ajustados.values():
            alvo[2] += self.altura_solo(*alvo[:2])
        tronco = base_des.copy()
        tronco[2] += self.altura_solo(*tronco[:2])
        return super().comando_ik(ajustados, tronco, yaw_des, vel_ctrl, filtro)

    def iniciar(self, modo, t, sentido=1.0):
        super().iniciar(modo, t, sentido)
        self.direcao_marcha = self.direcao_desejada if modo == 'ANDAR' else None
        # Usa passos maiores nos trechos livres, preservando a marcha de desvio.
        self.marcha_vx = .13 if self.acelerar_marcha else sim.base.MARCHA_VX
        self.marcha_rampa = 2.4 if self.acelerar_marcha else sim.base.MARCHA_RAMPA
        self.marcha_curso_max = self.marcha_vx * (2 * sim.base.MARCHA_PASSO)

    def pose_marcha(self, tau):
        if self.trote_curvo and self.direcao_marcha is None:
            return super().pose_marcha(tau)
        posicao, yaw = sim.base.ControladorPassos.pose_marcha(self, tau)
        if self.direcao_marcha is not None:
            rotacao = sim.base.rotz(self.direcao_marcha - yaw)
            posicao = self.origem + rotacao @ (posicao - self.origem)
        return posicao, yaw

    def passo_marcha(self, t):
        if self.trote_curvo and self.direcao_marcha is None:
            return super().passo_marcha(t)
        return sim.base.ControladorPassos.passo_marcha(self, t)

    def ajustar_navegacao(self, modo, erro):
        return super().ajustar_navegacao(modo, erro) if self.trote_curvo else modo
