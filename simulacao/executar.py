"""Loop de simulação, segurança e integração com a percepção acústica."""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path

from .caminhos import RAIZ
import json
import time
import numpy as np
import mujoco
import mujoco.viewer
from .cinematica import CinematicaInversa
from .sensores.percepcao import SileroVAD
from . import marcha_base as base
from .sensores.percepcao import (
    FS, Configuracao, FonteAcustica, PropagacaoAcusticaMultipla, PercepcaoVocal,
    PercepcaoAssincrona, LeituraVoz, wrap, MicrofonesMuJoCo, obter_posicoes_microfones,
)

class ControladorPassos(base.ControladorPassos):
    def ajustar_navegacao(self, modo, erro):
        return modo

    def __init__(self, model, data, ik, base_id):
        super().__init__(model, data, ik, base_id)
        self.estavel_desde = None
        self.vel_tronco = np.zeros(6)

    def recuperar_equilibrio(self, t, z, tilt):
        """Replanta os pes e estabiliza o tronco antes de liberar a marcha."""
        if z < .22 or tilt > np.deg2rad(45):
            return 'EMERGENCIA', self.ctrl_prev

        if self.modo != 'RECUPERANDO':
            if z >= base.ALTURA_MINIMA and tilt <= np.deg2rad(14):
                return None, None
            self.iniciar('RECUPERANDO', t)
            self.estavel_desde = None

        if t - self.inicio >= 3.0:
            return 'EMERGENCIA', self.ctrl_prev

        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
            self.base_id, self.vel_tronco, 0,
        )
        velocidade_xy = self.vel_tronco[3:5]
        centro = np.mean(list(self.anchors.values()), axis=0)
        base_des = centro.copy()
        base_des[:2] += np.clip(-.12 * velocidade_xy, -.04, .04)
        base_des[2] = self.z_ref
        comando = self.comando_ik(self.anchors, base_des, self.yaw_inicio, 4.0, .04)

        estavel = (
            z >= base.ALTURA_MINIMA and tilt < np.deg2rad(8)
            and np.linalg.norm(velocidade_xy) < .12
            and np.linalg.norm(self.vel_tronco[:3]) < .35
        )
        if not estavel:
            self.estavel_desde = None
        elif self.estavel_desde is None:
            self.estavel_desde = t
        elif t - self.estavel_desde >= .35:
            self.modo = None
            return 'RECUPERADO', comando
        return 'RECUPERANDO', comando


ESCUTAR_SOM = False
CONFIG = Configuracao()
PASTA = RAIZ


class Triangulador(base.Triangulador):
    """Historico exclusivo por ID; nao usa verdade de terreno."""
    def __init__(self):
        super().__init__()
        self.alvo_id = None
        self.condicao = None
        self.resultado = 'sem_observacoes'

    def adicionar(self,pos_xy,angulo_global,confianca,alvo_id):
        if alvo_id is None or confianca<=0 or not np.all(np.isfinite([*pos_xy,angulo_global,confianca])):
            return False
        if alvo_id != self.alvo_id:
            super().__init__()
            self.alvo_id = alvo_id
            self.condicao = None
            self.resultado = 'sem_observacoes'
        pos = np.asarray(pos_xy)
        if self.medidas and np.linalg.norm(pos-self.medidas[-1][0])<.08:
            return False
        if self.estimativa is not None:
            delta = self.estimativa-pos
            previsto = np.arctan2(delta[1],delta[0])
            if abs(wrap(previsto-angulo_global))>np.deg2rad(30):
                return False
        self.estimativa = None
        self.residuo = float('inf')
        self.medidas.append((pos.copy(),float(angulo_global),float(confianca)))
        self.medidas=self.medidas[-35:]
        if len(self.medidas)<2:
            self.resultado = 'observacoes_insuficientes'
            return True
        H=np.zeros((2,2)); b=np.zeros(2)
        for ponto,ang,w in self.medidas:
            u=np.array([np.cos(ang),np.sin(ang)])
            P=np.eye(2)-np.outer(u,u)
            H+=w*P; b+=w*(P@ponto)
        self.condicao = float(np.linalg.cond(H))
        if self.condicao>100:
            self.resultado = 'rejeitada_condicao'
            return True
        estimativa=np.linalg.solve(H,b)
        residuos=[]
        for ponto,ang,_ in self.medidas:
            u=np.array([np.cos(ang),np.sin(ang)])
            d=estimativa-ponto
            if np.dot(d,u)<0:
                self.resultado = 'rejeitada_geometria'
                return True
            # Determinante 2D: np.cross de vetores 2D foi removido no NumPy 2.5.
            residuos.append(abs(u[0]*d[1]-u[1]*d[0]))
        self.estimativa=estimativa
        self.residuo=float(np.median(residuos))
        self.resultado = 'aceita'
        return True


def estado_atual(leitura,t,cfg):
    """Expira tambem o ultimo resultado do worker: nao segue uma leitura congelada."""
    if leitura is None:
        return None
    referencia=leitura.confirmado_em if leitura.confirmado_em is not None else leitura.t
    if t-referencia>cfg.manutencao:
        return replace(leitura,estado='ALVO_PERDIDO',valido=False,confirmado=False,angulo_global=None,diagnostico='alvo_expirado')
    return leitura


def decidir_modo(leitura,t,yaw,modo,distancia,cfg, *, raio_chegada=base.RAIO_CHEGADA):
    r = estado_atual(leitura,t,cfg)
    if r is None or not r.valido or r.angulo_global is None:
        return 'SEM_SINAL',float('nan')
    erro = wrap(r.angulo_global-yaw)
    if distancia is not None and distancia<=raio_chegada:
        return 'CHEGOU',erro
    if modo == 'GIRAR':
        return ('ANDAR' if abs(erro)<=base.LIMIAR_ANDAR else 'GIRAR'),erro
    if modo == 'ANDAR':
        return ('GIRAR' if abs(erro)>=base.LIMIAR_GIRAR else 'ANDAR'),erro
    return ('GIRAR' if abs(erro)>base.LIMIAR_ANDAR else 'ANDAR'),erro


def criar_fontes(args):
    """Somente este trecho do simulador conhece posicoes, IDs e categorias reais."""
    rng = np.random.default_rng(args.seed_fonte)
    fontes=[]
    for nome,categoria,caminho,ganho,xy in [
        ('voz','voz',args.wav_voz,args.ganho_voz,args.pos_voz),
        ('motor','motor',args.wav_motor,args.ganho_motor,args.pos_motor),
        ('sirene','sirene',args.wav_sirene,args.ganho_sirene,args.pos_sirene),
    ]:
        if caminho is None or ganho==0:
            continue
        if xy is None:
            # Evita fontes inicialmente quase coincidentes para o cenario padrao.
            for _ in range(100):
                xy = base.sortear_fonte(rng,np.zeros(2))
                if all(np.linalg.norm(xy-f.xy)>.8 for f in fontes):
                    break
            else:
                raise ValueError('Nao foi possivel sortear fontes separadas')
        fonte = FonteAcustica.de_wav(caminho,xy,ganho,nome,categoria)
        fontes.append(fonte)
    return fontes


def marcar_fontes(viewer,fontes):
    cores={'voz':[.1,.85,.25,1], 'motor':[.8,.5,.1,1], 'sirene':[.8,.1,.2,1]}
    viewer.user_scn.ngeom=len(fontes)
    for i,f in enumerate(fontes):
        mujoco.mjv_initGeom(viewer.user_scn.geoms[i],mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.array([.11]*3),np.array([*f.xy,.12]),np.eye(3).ravel(),np.array(cores[f.categoria]))


class GraficoEspacial:
    def __init__(self,percepcao):
        import matplotlib.pyplot as plt
        self.plt=plt
        self.fig,self.ax=plt.subplots()
        self.line,=self.ax.plot(np.degrees(percepcao.srp.angulos),percepcao.srp.espectro)
        self.ax.set(xlabel='Azimute local (graus)',ylabel='SRP-PHAT',xlim=(-180,180),title='Picos espaciais; nao sao rotulos de voz')
        plt.show(block=False)

    def atualizar(self,p):
        if self.plt.fignum_exists(self.fig.number):
            self.line.set_ydata(p.srp.espectro.copy())
            self.ax.relim(); self.ax.autoscale_view(scalex=False)
            self.fig.canvas.draw_idle(); self.fig.canvas.flush_events()

    def close(self):
        self.plt.close(self.fig)


def argumentos(argv=None, cenario=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wav','--wav-voz',dest='wav_voz',type=Path,default=PASTA/'socorro.wav')
    p.add_argument('--wav-motor',type=Path,default=PASTA/'audios_v3'/'motor.wav',help='Padrao: motor sintetico incluido')
    p.add_argument('--wav-sirene',type=Path,default=PASTA/'audios_v3'/'sirene.wav',help='Padrao: sirene sintetica incluida')
    for nome in ('voz','motor','sirene'):
        p.add_argument('--ganho-'+nome,type=float,default=1,help='Ganho linear de emissao, nao negativo')
        p.add_argument('--pos-'+nome,nargs=2,type=float,metavar=('X','Y'),help='XY em metros; omitido = sorteio')
    p.add_argument('--fonte-x',type=float,help='Alias v2 para X da voz; exige --fonte-y')
    p.add_argument('--fonte-y',type=float,help='Alias v2 para Y da voz; exige --fonte-x')
    p.add_argument('--seed-fonte',type=int)
    p.add_argument('--limiar-vad',type=float,default=CONFIG.limiar_vad)
    p.add_argument('--resolucao-srp',type=float,default=CONFIG.resolucao_graus,help='Graus por ponto da grade')
    p.add_argument('--manutencao-alvo',type=float,default=CONFIG.manutencao,
                   help='Segundos seguindo a ultima direcao vocal confirmada (padrao: %(default)g)')
    p.add_argument('--beamforming',choices=['das','lcmv','mvdr'],default=CONFIG.beamforming)
    p.add_argument('--modelo-vad',type=Path)
    p.add_argument('--ocultar-fonte',action='store_true')
    p.add_argument('--mostrar-espectro',action='store_true')
    p.add_argument('--sem-audio',action='store_true')
    p.add_argument('--volume',type=float,default=.5)
    p.add_argument('--sem-visualizador',action='store_true',help='Headless; percepcao sincrona e deterministica')
    p.add_argument('--duracao',type=float,default=60,help='Segundos simulados; 0 = sem limite (somente com viewer)')
    p.add_argument('--log-json',type=Path,help='JSONL de percepcao/navegacao, sem verdade de terreno')
    p.add_argument('--gerar-ruidos',type=Path,help='Gera WAVs sinteticos motor/sirene e encerra')
    p.add_argument('--empurrao', nargs=3, type=float,
                   metavar=('TEMPO_S', 'FORCA_N', 'DURACAO_S'),
                   help='Aplica uma forca no eixo Y do mundo sobre o tronco')
    if cenario is not None:
        cenario.configurar_argumentos(p)
    a=p.parse_args(argv)
    if a.gerar_ruidos:
        gerar_ruidos(a.gerar_ruidos)
        return a
    if (a.fonte_x is None)!=(a.fonte_y is None):
        p.error('--fonte-x e --fonte-y devem ser usados juntos')
    if a.fonte_x is not None:
        if a.pos_voz is not None: p.error('Use --pos-voz ou --fonte-x/y, nao ambos')
        a.pos_voz=[a.fonte_x,a.fonte_y]
    if a.seed_fonte is not None and a.seed_fonte<0: p.error('Semente deve ser nao negativa')
    for nome in ('voz','motor','sirene'):
        caminho=getattr(a,'wav_'+nome)
        if caminho is not None and not caminho.is_file(): p.error(f'WAV ausente: {caminho}')
        ganho=getattr(a,'ganho_'+nome)
        xy=getattr(a,'pos_'+nome)
        if not np.isfinite(ganho) or ganho<0 or xy is not None and not np.all(np.isfinite(xy)):
            p.error('Ganhos/posicoes invalidos')
    if cenario is not None:
        cenario.validar_argumentos(p, a)
    if not np.isfinite(a.duracao) or a.duracao<0 or a.sem_visualizador and a.duracao==0:
        p.error('Duracao deve ser positiva no modo headless')
    if a.empurrao is not None:
        inicio, forca, duracao = a.empurrao
        if (not np.all(np.isfinite(a.empurrao)) or inicio < base.TEMPO_ESTABILIZACAO
                or forca == 0 or duracao <= 0
                or (a.duracao > 0 and inicio + duracao > a.duracao)):
            p.error('--empurrao exige inicio >= 2 s, forca diferente de zero e duracao positiva dentro da simulacao')
    if not np.isfinite(a.volume) or not 0<=a.volume<=1: p.error('Volume deve estar entre 0 e 1')
    try:
        replace(CONFIG,limiar_vad=a.limiar_vad,resolucao_graus=a.resolucao_srp,manutencao=a.manutencao_alvo)
    except ValueError as exc:
        p.error(str(exc))
    return a


def gerar_ruidos(pasta):
    from scipy.io import wavfile
    pasta.mkdir(parents=True,exist_ok=True)
    t=np.arange(6*FS)/FS
    rng=np.random.default_rng(51)
    motor=.2*(np.sin(2*np.pi*120*t)+.3*np.sin(2*np.pi*720*t)+.2*np.sin(2*np.pi*1440*t))+.01*rng.normal(size=len(t))
    sirene=.5*np.sin(2*np.pi*np.cumsum(1000+500*np.sin(2*np.pi*.8*t))/FS)
    for nome,x in [('motor',motor),('sirene',sirene)]:
        wavfile.write(str(pasta/(nome+'.wav')),FS,x.astype(np.float32))
    print(f'Ruido sintetico de motor e sirene gerado em {pasta.resolve()}; nao sao gravacoes reais.')


def main(argv=None, *, cenario=None, experimento=None, tipo_controlador=ControladorPassos):
    PASTA_PROJETO = RAIZ
    CAMINHO_MODELO = (
        PASTA_PROJETO
        / "modelo_spot"
        / "boston_dynamics_spot"
        / "scene_microfones_v4.xml"
    )
    args=argumentos(argv, cenario)
    if args.gerar_ruidos: return 0
    cfg=replace(CONFIG,limiar_vad=args.limiar_vad,resolucao_graus=args.resolucao_srp,
                manutencao=args.manutencao_alvo,beamforming=args.beamforming)
    fontes=criar_fontes(args)
    # Somente arrays misturados entram no processador abaixo, sem objetos Fonte.
    
    percepcao=PercepcaoVocal(cfg,SileroVAD(args.modelo_vad))
    triangulador=Triangulador()
    model = (mujoco.MjModel.from_xml_path(str(CAMINHO_MODELO)) if cenario is None
             else cenario.criar_modelo(args))
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0); mujoco.mj_forward(model,data)
    propagacao = (PropagacaoAcusticaMultipla(fontes, seed=args.seed_fonte) if cenario is None
                  else cenario.criar_propagacao(args, fontes, model, data))
    ik=CinematicaInversa(model,data)
    b=model.body('body').id
    microfones=MicrofonesMuJoCo(model,data)
    print('Sites locais XYZ (m):', model.site_pos[microfones.ids].tolist())
    ctrl=(tipo_controlador(model,data,ik,b) if cenario is None
          else cenario.criar_controlador(model,data,ik,b))
    if experimento is not None:
        experimento.iniciar(args, fontes, cfg, model, cenario)
    janela=int(round(cfg.janela*FS)); bloco=int(round(cfg.intervalo*FS))
    buffer=np.zeros((4,0))
    historico_microfones=[]
    max_blocos=int(round(cfg.janela/cfg.intervalo))
    if not np.isclose(max_blocos*cfg.intervalo,cfg.janela):
        raise ValueError("A janela deve conter um numero inteiro de blocos de captura")
    proxima=base.TEMPO_ESTABILIZACAO+cfg.intervalo
    r=None; emergencia=False; transicao_ate=0.; ultimo_log=-1
    empurrao_iniciado = False
    max_tilt=0.; min_altura=float('inf')
    versao = 'V4' if cenario is None else 'V5'
    print(f'{versao}: {len(fontes)} fontes, Silero ONNX, SRP seis pares, {cfg.beamforming}; coordenadas isoladas do navegador.')
    print('Headless = inferencia sincrona reproduzivel; viewer = worker sem backlog.')
    with ExitStack() as recursos:
        worker=None
        if not args.sem_visualizador:
            worker=PercepcaoAssincrona(percepcao); recursos.callback(worker.close)
        grafico=None
        if args.mostrar_espectro:
            grafico=GraficoEspacial(percepcao); recursos.callback(grafico.close)
        monitor=None
        if ESCUTAR_SOM and not args.sem_audio and not args.sem_visualizador:
            try:
                from .sensores.monitor_audio import MonitorAudio
                escuta=PropagacaoAcusticaMultipla(fontes,seed=29,leitor_microfones=microfones.posicoes)
                monitor=recursos.enter_context(MonitorAudio(escuta.capturar_bruto,escuta.sos,args.volume))
            except Exception as exc:
                print(f'Escuta indisponivel: {exc}; percepcao continua.')
        viewer=None if args.sem_visualizador else recursos.enter_context(mujoco.viewer.launch_passive(model,data))
        log=recursos.enter_context(args.log_json.open('w',encoding='utf-8')) if args.log_json else None
        if viewer is not None and not args.ocultar_fonte: marcar_fontes(viewer,fontes)
        while (viewer is None or viewer.is_running()) and (args.duracao==0 or data.time<args.duracao):
            tic=time.perf_counter(); t=float(data.time)
            pos=data.xpos[b,:2].copy(); yaw=base.yaw_atual(data,b)
            mic_mundo=microfones.atualizar(data)
            pos_nav, yaw_nav, mic_nav = pos, yaw, mic_mundo
            if cenario is not None and cenario.sensor_pose is not None:
                pos_nav, yaw_nav, mic_nav = cenario.sensor_pose.medir(t, pos, yaw, mic_mundo)
            R=data.xmat[b].reshape(3,3); z=float(data.xpos[b,2])
            tilt=float(np.arccos(np.clip(R[2,2],-1,1)))
            if monitor is not None:
                monitor.atualizar(pos,yaw)
                if monitor.erro: print(f'Falha na escuta: {monitor.erro}'); monitor=None
            if worker is not None:
                novo=worker.receber()
                if novo is not None:
                    r=novo
                    if r.confirmado:
                        triangulador.adicionar(r.pos,r.angulo_global,r.confianca,r.alvo_id)
                    if grafico: grafico.atualizar(percepcao)
            if t>=proxima:
                # Captura somente audio passado, em blocos contiguos; nao le o futuro.
                canais=propagacao.capturar_bruto(proxima-cfg.intervalo,pos,yaw,bloco,mic_mundo)
                historico_microfones.append(mic_nav.copy())
                historico_microfones=historico_microfones[-max_blocos:]
                proxima+=cfg.intervalo
                buffer=np.concatenate([buffer,canais],axis=1)[:,-janela:]
                if buffer.shape[1]>=janela:
                    if worker is not None:
                        worker.enviar(buffer,t,mic_nav[:,:2].mean(axis=0),yaw_nav,np.stack(historico_microfones))
                    else:
                        r=percepcao.processar(buffer,t,mic_nav[:,:2].mean(axis=0),yaw_nav,np.stack(historico_microfones))
                        atualizou = r.confirmado and triangulador.adicionar(r.pos,r.angulo_global,r.confianca,r.alvo_id)
                        if experimento is not None:
                            experimento.acustica(r, percepcao, triangulador, atualizou)
                        if grafico: grafico.atualizar(percepcao)
            estado_equilibrio, comando_equilibrio = None, None
            if t>=base.TEMPO_ESTABILIZACAO:
                max_tilt=max(max_tilt,tilt); min_altura=min(min_altura,z)
                if not emergencia:
                    if np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)):
                        if experimento is None or experimento.recuperacao:
                            estado_equilibrio, comando_equilibrio = ctrl.recuperar_equilibrio(t, z, tilt)
                        elif z < .22 or tilt > np.deg2rad(45):
                            estado_equilibrio = 'EMERGENCIA'
                    else:
                        estado_equilibrio = 'EMERGENCIA'
                    if estado_equilibrio == 'EMERGENCIA':
                        print(f'PARADA SEGURANCA z={z:.3f} inclinacao={np.degrees(tilt):.1f}')
                        emergencia = True
            if emergencia:
                data.ctrl[:]=ctrl.ctrl_prev
            elif t<base.TEMPO_ESTABILIZACAO:
                data.ctrl[:]=ctrl.home_ctrl
            elif estado_equilibrio is not None:
                data.ctrl[:] = comando_equilibrio
                transicao_ate = t
                if estado_equilibrio == 'RECUPERADO':
                    print(f'>>> EQUILIBRIO RECUPERADO, t={t:.2f}s')
            else:
                atual=estado_atual(r,t,cfg)
                distancia=triangulador.distancia(pos_nav) if atual is not None and atual.alvo_id==triangulador.alvo_id else None
                raio_chegada = base.RAIO_CHEGADA if cenario is None else cenario.raio_chegada
                desejado,erro=decidir_modo(r,t,yaw_nav,ctrl.modo,distancia,cfg,raio_chegada=raio_chegada)
                desejado = ctrl.ajustar_navegacao(desejado, erro)
                corrigir_giro = False
                redirecionar = False
                if cenario is not None:
                    desejado, erro, redirecionar = cenario.navegar(
                        pos_nav, yaw_nav, ctrl, desejado, erro, triangulador, atual, yaw_controle=yaw)
                    corrigir_giro = (desejado == ctrl.modo == 'GIRAR'
                                     and np.sign(erro) != ctrl.sentido)
                sentido=np.sign(erro) if np.isfinite(erro) else 1
                if ctrl.modo is None:
                    ctrl.iniciar(desejado,t,sentido)
                elif (ctrl.modo!=desejado or corrigir_giro or redirecionar) and ctrl.pode_trocar(t):
                    ctrl.iniciar(desejado,t+base.TEMPO_TRANSICAO,sentido)
                    transicao_ate=t+base.TEMPO_TRANSICAO
                # Alvo perdido: completa no maximo o ciclo ativo, nao reinicia marcha.
                data.ctrl[:]=ctrl.ctrl_prev if ctrl.modo in ('SEM_SINAL','CHEGOU') or t<transicao_ate else ctrl.comando(t)
            forca_y = 0.0
            if args.empurrao is not None:
                inicio, forca, duracao = args.empurrao
                if inicio <= t < inicio + duracao:
                    forca_y = forca
                    if not empurrao_iniciado:
                        print(f'>>> EMPURRAO t={t:.2f}s, Fy={forca:g} N, duracao={duracao:g}s')
                        empurrao_iniciado = True
            data.xfrc_applied[b, 1] += forca_y
            forca_cenario = None
            if cenario is not None:
                forca_cenario = cenario.forca(t, ctrl.modo if not emergencia else 'EMERGENCIA')
                data.xfrc_applied[b, :2] += forca_cenario
            if experimento is not None:
                modo = 'EMERGENCIA' if emergencia else estado_equilibrio or ctrl.modo or 'ESTABILIZANDO'
                experimento.passo(model, data, b, pos, z, R, yaw, tilt, modo, triangulador,
                                  estado_atual(r,t,cfg))
            mujoco.mj_step(model,data)
            if forca_cenario is not None:
                data.xfrc_applied[b, :2] -= forca_cenario
            data.xfrc_applied[b, 1] -= forca_y
            amostra=int(data.time*2)
            if amostra!=ultimo_log:
                ultimo_log=amostra
                atual=estado_atual(r,t,cfg)
                dist=triangulador.distancia(pos_nav) if atual is not None and atual.alvo_id==triangulador.alvo_id else None
                picos=[] if atual is None else [dict(graus=round(np.degrees(c.angulo),1),srp=round(c.espacial,3),vad=round(c.voz,3)) for c in atual.candidatos]
                registro=dict(t=round(t,3),modo='EMERGENCIA' if emergencia else estado_equilibrio or ctrl.modo or 'ESTABILIZANDO',estado_voz=atual.estado if atual else 'SEM_VOZ',
                              prob_voz=atual.prob_voz if atual else 0,doa_voz=np.degrees(wrap(atual.angulo_global-yaw_nav)) if atual and atual.valido else None,
                              conf_doa=atual.confianca if atual else 0,n_candidatos=len(picos),dist_est=dist,
                              yaw=np.degrees(yaw),z=z,inclinacao=np.degrees(tilt),medidas=len(triangulador.medidas),
                              alvo_id=atual.alvo_id if atual else None,picos=picos,processamento_ms=atual.processamento_ms if atual else 0)
                registro['microfones_xyz']=np.round(mic_mundo,6).tolist()
                if cenario is not None:
                    registro.update(cenario.registro(pos, triangulador))
                    registro.update(pos_est_x=float(pos_nav[0]), pos_est_y=float(pos_nav[1]),
                                    yaw_est_graus=float(np.degrees(yaw_nav)),
                                    erro_pose_xy_m=float(np.linalg.norm(pos_nav-pos)),
                                    erro_pose_yaw_graus=float(np.degrees(wrap(yaw_nav-yaw))))
                registro['limiar_vad']=cfg.limiar_vad
                registro['diagnostico_voz']=atual.diagnostico if atual else 'aguardando_audio'
                idade_voz=(max(0.,t-atual.confirmado_em)
                           if atual is not None and atual.confirmado_em is not None else None)
                registro['sem_confirmacao_s']=idade_voz
                registro['memoria_restante_s']=(max(0.,cfg.manutencao-idade_voz)
                                                if idade_voz is not None else None)
                print(json.dumps(registro,ensure_ascii=False))
                if log: log.write(json.dumps(registro,ensure_ascii=False)+'\n'); log.flush()
            if viewer is not None:
                viewer.sync()
                resto=model.opt.timestep-(time.perf_counter()-tic)
                if resto>0: time.sleep(resto)
    print(f'Fim: t={data.time:.2f}s, tilt_max={np.degrees(max_tilt):.2f} graus, z_min={min_altura:.3f}m; emergencia={emergencia}')
    return int(emergencia)


if __name__=='__main__':
    raise SystemExit(main())
