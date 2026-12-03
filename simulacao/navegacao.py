"""Desvio de obstáculos, exploração acústica e chegada."""
from heapq import heappop, heappush

import numpy as np

from . import executar as sim


class DesvioObstaculos:
    def __init__(self, model):
        self.limites = []
        for indice in range(model.ngeom):
            geom = model.geom(indice)
            if not geom.name.startswith('obstaculo_'):
                continue
            margem = geom.size[:2] + .37
            self.limites.append((geom.pos[:2] - margem, geom.pos[:2] + margem))
        self.rota = []
        self.concluidos = 0

    def caminho_livre(self, origem, destino):
        delta = destino - origem
        for inferior, superior in self.limites:
            entrada, saida = 0.0, 1.0
            for eixo in range(2):
                if abs(delta[eixo]) < 1e-9:
                    if not inferior[eixo] < origem[eixo] < superior[eixo]:
                        break
                    continue
                cruzamentos = (np.array([inferior[eixo], superior[eixo]]) - origem[eixo]) / delta[eixo]
                entrada = max(entrada, min(cruzamentos))
                saida = min(saida, max(cruzamentos))
                if entrada >= saida:
                    break
            else:
                return False
        return True

    def planejar(self, origem, destino):
        pontos = [origem, destino]
        # Cantos externos dão folga para a aproximação aos pontos intermediários.
        for inferior, superior in self.limites:
            folga = np.array([.14, .25])
            baixo, alto = inferior - folga, superior + folga
            pontos.extend(np.array([x, y]) for x in (baixo[0], alto[0]) for y in (baixo[1], alto[1]))

        fila = [(0.0, 0, [])]
        visitados = set()
        while fila:
            distancia, atual, caminho = heappop(fila)
            if atual in visitados:
                continue
            if atual == 1:
                return [pontos[i] for i in caminho]
            visitados.add(atual)
            for vizinho, ponto in enumerate(pontos):
                if vizinho not in visitados and self.caminho_livre(pontos[atual], ponto):
                    custo = distancia + float(np.linalg.norm(ponto - pontos[atual]))
                    heappush(fila, (custo, vizinho, caminho + [vizinho]))
        return []

    def navegar(self, pos, yaw, desejado, erro):
        direcao = None
        if desejado not in ('SEM_SINAL', 'CHEGOU'):
            angulo = yaw + erro
            direcao = np.array([np.cos(angulo), np.sin(angulo)])
        perto_da_saida = (
            len(self.rota) == 1 and direcao is not None
            and np.linalg.norm(self.rota[0] - pos) < .32
            and self.caminho_livre(pos, pos + 1.55 * direcao)
        )
        if self.rota and (perto_da_saida or np.linalg.norm(self.rota[0] - pos) < .14):
            self.rota.pop(0)
            if not self.rota:
                self.concluidos += 1
                print(f'>>> DESVIO CONCLUIDO em x={pos[0]:.2f}, y={pos[1]:.2f}', flush=True)
        if not self.rota and direcao is not None:
            destino = pos + 1.55 * direcao
            if not self.caminho_livre(pos, destino):
                for alcance in (1.8, 2.2, 2.6):
                    destino = pos + alcance * direcao
                    if self.caminho_livre(destino, destino):
                        # O destino projetado comprova a saída do desvio.
                        # Após o último canto, a voz volta a guiar a marcha.
                        self.rota = self.planejar(pos, destino)[:-1]
                        if self.rota:
                            print(f'>>> DESVIO INICIADO com {len(self.rota)} pontos', flush=True)
                            break
                if not self.rota:
                    return 'SEM_SINAL', float('nan')
        return desejado, erro

class NavegadorTerreno:
    def __init__(self, model, *, exploracao, raio_chegada):
        self.desvio = DesvioObstaculos(model)
        self.exploracao = exploracao
        self.raio_chegada = raio_chegada
        self.origem_exploracao = None
        self.alvo_exploracao = None
        self.lado_exploracao = 1
        self.triangulacao_boa = False
        self.alvo_chegada = None

    def explorar(self, pos, angulo, tri, leitura):
        if not self.exploracao or leitura is None or leitura.alvo_id is None:
            return None
        if leitura.alvo_id != self.alvo_exploracao:
            self.alvo_exploracao = leitura.alvo_id
            self.origem_exploracao = None
            self.lado_exploracao = 1
            self.triangulacao_boa = False
        condicao = tri.condicao if tri.alvo_id == leitura.alvo_id else None
        limite = 100 if self.triangulacao_boa else 95
        self.triangulacao_boa = (
            condicao is not None and condicao <= limite
            and tri.estimativa is not None and tri.residuo <= .25
        )
        if self.triangulacao_boa:
            self.origem_exploracao = None
            return None

        if self.origem_exploracao is not None:
            transversal = np.array([-np.sin(self.eixo_exploracao), np.cos(self.eixo_exploracao)])
            if self.lado_exploracao * np.dot(pos - self.origem_exploracao, transversal) >= .48:
                self.lado_exploracao *= -1
                self.origem_exploracao = None

        for lado in (self.lado_exploracao, -self.lado_exploracao):
            direcao = angulo + lado * np.deg2rad(35)
            destino = pos + .65 * np.array([np.cos(direcao), np.sin(direcao)])
            if self.desvio.caminho_livre(pos, destino):
                if self.origem_exploracao is None or lado != self.lado_exploracao:
                    self.origem_exploracao = pos.copy()
                    self.eixo_exploracao = angulo
                    self.lado_exploracao = lado
                return direcao
        self.origem_exploracao = None
        return None

    def navegar(self, pos, yaw, ctrl, desejado, erro, triangulador=None, leitura=None, *, yaw_controle=None):
        ctrl.direcao_desejada = None
        if leitura is not None and leitura.valido and leitura.alvo_id is not None:
            if desejado == 'CHEGOU':
                self.alvo_chegada = leitura.alvo_id
            elif self.alvo_chegada == leitura.alvo_id and triangulador is not None:
                distancia = triangulador.distancia(pos)
                if distancia is None or distancia <= self.raio_chegada + .10:
                    desejado = 'CHEGOU'
                else:
                    self.alvo_chegada = None
        if desejado in ('SEM_SINAL', 'CHEGOU'):
            self.origem_exploracao = None
            # Guarda os pontos de contorno para retomar após nova confirmação vocal.
            # A troca de marcha continua ocorrendo no fim do ciclo de apoio.
            return desejado, erro, False

        desejado, erro = self.desvio.navegar(pos, yaw, desejado, erro)
        direcao = None
        if self.desvio.rota:
            self.origem_exploracao = None
            dx, dy = self.desvio.rota[0] - pos
            direcao = np.arctan2(dy, dx)
        elif desejado == 'ANDAR' and triangulador is not None:
            direcao = self.explorar(pos, yaw + erro, triangulador, leitura)
        else:
            self.origem_exploracao = None
        ctrl.acelerar_marcha = not self.desvio.rota and self.origem_exploracao is None
        marcha_rapida = ctrl.marcha_vx > sim.base.MARCHA_VX
        trocar_ritmo = ctrl.modo == 'ANDAR' and marcha_rapida != ctrl.acelerar_marcha
        if (direcao is None and not ctrl.trote_curvo and self.desvio.concluidos and desejado in ('ANDAR', 'GIRAR')
              and abs(erro) < np.deg2rad(75)):
            direcao = yaw + erro
        if direcao is None:
            return desejado, erro, trocar_ritmo or ctrl.direcao_marcha is not None
        if yaw_controle is not None:
            direcao = sim.wrap(direcao - yaw + yaw_controle)
        ctrl.direcao_desejada = direcao
        redirecionar = (trocar_ritmo or ctrl.direcao_marcha is None
                       or abs(sim.wrap(direcao - ctrl.direcao_marcha)) > np.deg2rad(12))
        return 'ANDAR', 0.0, redirecionar
