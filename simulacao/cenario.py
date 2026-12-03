"""Composição dos componentes usados no loop da v5."""
import numpy as np

from . import executar as sim
from .config import configurar_argumentos, validar_argumentos
from .locomocao import ControladorTerreno
from .navegacao import NavegadorTerreno
from .perturbacoes import EmpurroesAleatorios
from .sensores.acustica import PropagacaoAmbiente
from .sensores.pose import PoseSimulada
from .terreno import criar_terreno


class CenarioTerreno:
    raio_chegada = .32
    configurar_argumentos = staticmethod(configurar_argumentos)
    validar_argumentos = staticmethod(validar_argumentos)

    def criar_modelo(self, args):
        self.sensor_pose = None
        if args.pose_incerta:
            self.sensor_pose = PoseSimulada(args.seed_teste, args.ruido_posicao, args.ruido_yaw,
                                          args.deriva_posicao, args.deriva_yaw)
            print('POSE INCERTA: ruido e deriva planares ativos')
        self.trote_curvo = not args.sem_trote_curvo
        rng_terreno, rng_empurroes = map(np.random.default_rng, np.random.SeedSequence(args.seed_teste).spawn(2))
        model, self.relevo = criar_terreno(args.altura_terreno, rng_terreno)
        self.navegador = NavegadorTerreno(model, exploracao=not args.sem_exploracao_acustica,
                                         raio_chegada=self.raio_chegada)
        self.empurroes = EmpurroesAleatorios(args, rng_empurroes)
        print(f'TERRENO V5 seed={args.seed_teste}, altura_max={args.altura_terreno:.3f} m')
        return model

    def criar_controlador(self, model, data, ik, base_id):
        return ControladorTerreno(model, data, ik, base_id, self.relevo, trote_curvo=self.trote_curvo)

    def criar_propagacao(self, args, fontes, model, data):
        if not args.acustica_ambiente:
            return sim.PropagacaoAcusticaMultipla(fontes, seed=args.seed_fonte)
        propagacao = PropagacaoAmbiente(fontes, args.seed_fonte, args.reflexao,
                                       args.sombra_chassi, args.ruido_atuadores)
        propagacao.vincular(model, data)
        print(f'Acustica ambiente: reflexao={args.reflexao:g}, '
              f'sombra={args.sombra_chassi:g}, ruido_atuadores={args.ruido_atuadores:g}')
        return propagacao

    @property
    def desvio(self):
        return self.navegador.desvio

    def forca(self, t, modo):
        return self.empurroes.forca(t, modo)

    def navegar(self, pos, yaw, ctrl, desejado, erro, triangulador=None, leitura=None, *, yaw_controle=None):
        return self.navegador.navegar(pos, yaw, ctrl, desejado, erro, triangulador, leitura,
                                     yaw_controle=yaw_controle)

    def registro(self, pos, triangulador):
        xy = triangulador.estimativa
        condicao = triangulador.condicao
        return dict(pos_x=float(pos[0]), pos_y=float(pos[1]),
                    tri_est_x=None if xy is None else float(xy[0]),
                    tri_est_y=None if xy is None else float(xy[1]),
                    tri_condicao=condicao if condicao is not None and np.isfinite(condicao) else None,
                    tri_resultado=triangulador.resultado,
                    exploracao_acustica=self.navegador.origem_exploracao is not None,
                    empurroes_aleatorios=self.empurroes.total,
                    desvio_ativo=bool(self.desvio.rota),
                    desvios_concluidos=self.desvio.concluidos)
