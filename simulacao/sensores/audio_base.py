"""Componentes compartilhados da percepção acústica."""
from dataclasses import dataclass, field
from pathlib import Path
from math import gcd
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from ..caminhos import RAIZ
from scipy.io import wavfile
from scipy.signal import resample_poly, butter, sosfiltfilt

FS = 48000
C = 343.0
MICS = np.array([[.12,.09], [.12,-.09], [-.12,.09], [-.12,-.09]])


def wrap(a):
    return float(np.arctan2(np.sin(a), np.cos(a)))


@dataclass(frozen=True)
class Configuracao:
    # Tempos em segundos; angulos da API em radianos.
    janela: float = 1.024       # 32 frames Silero, incluindo aquecimento temporal
    intervalo: float = .256    # 8 frames Silero novos por decisao
    limiar_vad: float = .60     # ajuste experimental para socorro.wav; nao universal
    histerese_vad: float = .10  # menor limiar somente para confirmar o mesmo alvo
    resolucao_graus: float = 2.0
    manutencao: float = 8.0     # s desde a ultima voz confirmada; tolera pausas de fala
    salto_graus: float = 30.0  # associacao ao mesmo rastreio, nao identidade biometrica
    confirmacoes: int = 2      # decisoes positivas da mesma direcao na janela abaixo
    janela_confirmacao: float = 1.024  # s; tolera pausas curtas, sem acumular indefinidamente
    margem_vad: float = .08    # evidencia direcional minima entre fontes distintas
    confianca_min: float = .12 # contraste espacial (heuristica, nao probabilidade)
    max_candidatos: int = 4
    beamforming: str = 'mvdr'   # 'das' e 'lcmv' disponiveis para comparacao
    carga_lcmv: float = .03     # regularizacao adimensional para matriz de steering

    def __post_init__(self):
        if not (0 < self.limiar_vad < 1 and 0 <= self.histerese_vad < self.limiar_vad):
            raise ValueError('Limiar VAD deve estar em (0,1); histerese menor que limiar')
        if not (0 < self.intervalo <= self.janela and self.janela >= .512):
            raise ValueError('Use janela >= .512 s e 0 < intervalo <= janela')
        if not (0 < self.resolucao_graus <= 30 and self.manutencao >= 0):
            raise ValueError('Resolucao deve estar em (0,30] graus e manutencao >= 0 s')
        if self.beamforming not in ('das', 'lcmv', 'mvdr') or self.confirmacoes < 1:
            raise ValueError('Beamforming invalido ou numero de confirmacoes < 1')
        if not np.isfinite(self.janela_confirmacao) or self.janela_confirmacao < self.intervalo:
            raise ValueError('Janela de confirmacao deve ser finita e >= intervalo')


@dataclass
class FonteAcustica:
    """Verdade de terreno: usada exclusivamente pelo simulador e avaliacao."""
    identificador: str
    categoria: str
    audio: np.ndarray
    xy: np.ndarray
    ganho: float = 1.0

    def __post_init__(self):
        self.audio = np.asarray(self.audio, dtype=float).reshape(-1)
        self.xy = np.asarray(self.xy, dtype=float).copy()
        if len(self.audio) < 2 or not np.all(np.isfinite(self.audio)):
            raise ValueError('Audio vazio/nao finito')
        if self.xy.shape != (2,) or not np.all(np.isfinite(self.xy)) or not np.isfinite(self.ganho) or self.ganho < 0:
            raise ValueError('Posicao/ganho invalido')

    @classmethod
    def de_wav(cls, caminho, xy, ganho, identificador, categoria):
        fs, x = wavfile.read(str(caminho))
        if np.issubdtype(x.dtype, np.integer):
            if x.dtype == np.uint8:
                x = (x.astype(float)-128)/128
            else:
                info = np.iinfo(x.dtype)
                x = x.astype(float)/max(abs(info.min), info.max)
        else:
            x = x.astype(float)
        if x.ndim == 2:
            x = x.mean(axis=1)
        if fs != FS:
            fator = gcd(int(fs), FS)
            x = resample_poly(x, FS//fator, int(fs)//fator)
        # Sem normalizacao por janela ou fonte: ganhos dos WAVs sao preservados.
        return cls(identificador, categoria, x, xy, ganho)


class PropagacaoAcusticaMultipla:
    def __init__(self, fontes, seed=11, ruido=.002):
        self.fontes = tuple(fontes)
        self.rng = np.random.default_rng(seed)
        self.ruido = float(ruido)
        self.sos = butter(3, [150, 6000], btype='bandpass', fs=FS, output='sos')

    def capturar_bruto(self, t, pos_xy, yaw, n_amostras):
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c,-s],[s,c]])
        mics = np.asarray(pos_xy)+MICS @ rot.T
        tempos = float(t)+np.arange(n_amostras)/FS
        canais = np.zeros((4,n_amostras))
        for fonte in self.fontes:
            for i, mic in enumerate(mics):
                r = float(np.linalg.norm(fonte.xy-mic))
                indices = np.mod((tempos-r/C)*FS, len(fonte.audio))
                i0 = indices.astype(np.int64)
                frac = indices-i0
                x = (1-frac)*fonte.audio[i0]+frac*fonte.audio[(i0+1)%len(fonte.audio)]
                canais[i] += fonte.ganho/max(r,.5)*x
        canais += self.rng.normal(0,self.ruido,canais.shape)
        return canais


class SileroVAD:
    """ONNX v6: frames 512 a 16 kHz + contexto 64; estados isolados por feixe.

    Cada janela sobreposta tem 1.024 s. Reinicia-se o lote (candidatos mudam),
    mantendo estado/contexto dentro da janela; pontua somente os ultimos 256 ms.
    Nao mistura estados de direcoes distintas. Nao depende de torch.
    """
    def __init__(self, modelo=None):
        import onnxruntime as ort
        modelo = Path(modelo or RAIZ/'modelos_v3'/'silero_vad.onnx')
        if not modelo.is_file():
            raise FileNotFoundError(f'Modelo Silero ONNX ausente: {modelo}. Veja README_spot_v3.md')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(modelo), sess_options=opts, providers=['CPUExecutionProvider'])
        if {i.name for i in self.session.get_inputs()} != {'input','state','sr'}:
            raise ValueError('Interface ONNX incompativel: requer input/state/sr do Silero v6')

    def probabilidades(self, sinais, fs=FS):
        x = np.atleast_2d(sinais).astype(np.float32)
        if not np.all(np.isfinite(x)):
            raise ValueError('Audio VAD nao finito')
        if fs != 16000:
            fator = gcd(fs,16000)
            x = resample_poly(x,16000//fator,fs//fator,axis=1).astype(np.float32)
        # Amplitude PCM float preservada, sem AGC que amplificaria silencio.
        x = np.clip(x,-1,1)
        batch = len(x)
        state = np.zeros((2,batch,128),np.float32)
        context = np.zeros((batch,64),np.float32)
        probs = []
        for inicio in range(0,x.shape[1]-511,512):
            frame = np.concatenate([context,x[:,inicio:inicio+512]],axis=1)
            p,state = self.session.run(None, {'input':frame,'state':state,'sr':np.array(16000,np.int64)})
            context = frame[:,-64:].copy()
            probs.append(p[:,0])
        if not probs:
            return np.zeros(batch)
        # Percentil 75 preserva segmentos curtos de fala; nao e reconhecimento de palavras.
        return np.quantile(np.asarray(probs)[-8:],.75,axis=0)


@dataclass
class Candidato:
    angulo: float
    espacial: float
    voz: float = 0.0


@dataclass
class LeituraVoz:
    t: float
    pos: np.ndarray
    yaw: float
    estado: str = 'SEM_VOZ'
    angulo_global: float | None = None
    prob_voz: float = 0.0
    confianca: float = 0.0
    valido: bool = False
    confirmado: bool = False
    alvo_id: int | None = None
    confirmado_em: float | None = None
    candidatos: list = field(default_factory=list)
    processamento_ms: float = 0.0
    diagnostico: str = 'aguardando'


class RastreadorVoz:
    def __init__(self, cfg):
        self.cfg = cfg
        self.angulo = None
        self.ultimo = -float('inf')
        self.id = 0
        self.pendente = None
        self.contagem = 0
        self.pendente_em = -float('inf')

    def atualizar(self,t,pos,yaw,candidato,prob,candidatos):
        r = LeituraVoz(t,np.asarray(pos).copy(),yaw,prob_voz=float(prob),candidatos=candidatos)
        r.diagnostico = 'sem_evidencia_vocal'
        if self.pendente is not None and t-self.pendente_em>self.cfg.janela_confirmacao:
            self.pendente = None
            self.contagem = 0
        if self.angulo is not None and t-self.ultimo>self.cfg.manutencao:
            self.angulo = None
            self.pendente = None
            self.contagem = 0
        if candidato is not None:
            global_ = wrap(yaw+candidato.angulo)
            mesmo = self.angulo is not None and abs(wrap(global_-self.angulo))<=np.deg2rad(self.cfg.salto_graus)
            pendente_igual = self.pendente is not None and abs(wrap(global_-self.pendente))<np.deg2rad(self.cfg.salto_graus)
            limiar = self.cfg.limiar_vad-(self.cfg.histerese_vad if mesmo or pendente_igual else 0)
            r.diagnostico = ('vad_abaixo_limiar' if candidato.voz<limiar else
                            'contraste_espacial_baixo' if candidato.espacial<self.cfg.confianca_min else
                            'aguardando_confirmacao')
            if candidato.voz>=limiar and candidato.espacial>=self.cfg.confianca_min:
                if mesmo:
                    self.angulo = wrap(self.angulo+.35*wrap(global_-self.angulo))
                    self.ultimo = t
                    self.pendente = None
                    self.contagem = 0
                elif self.angulo is None:
                    if self.pendente is not None and abs(wrap(global_-self.pendente))<np.deg2rad(self.cfg.salto_graus):
                        self.contagem += 1
                    else:
                        self.pendente, self.contagem = global_,1
                        self.pendente_em = t
                    if self.contagem>=self.cfg.confirmacoes:
                        self.id += 1
                        self.angulo,self.ultimo = global_,t
                        self.pendente = None
                        self.contagem = 0
                # Enquanto o alvo antigo vale, outra direcao nao o substitui.
                elif not mesmo:
                    r.diagnostico='salto_angular_rejeitado'
                if self.angulo is not None and self.ultimo==t:
                    r.estado='VOZ_LOCALIZADA'
                    r.valido=r.confirmado=True
                    r.angulo_global=self.angulo
                    r.alvo_id=self.id
                    r.confirmado_em=self.ultimo
                    r.confianca=candidato.espacial
                    r.prob_voz=candidato.voz
                    r.diagnostico='voz_confirmada'
                    return r
            elif self.angulo is None and not pendente_igual:
                self.pendente = None
                self.contagem = 0
        else:
            self.pendente = None
            self.contagem = 0
        if self.angulo is not None:
            r.estado='ALVO_TEMPORARIO'
            r.valido=True
            r.angulo_global=self.angulo
            r.alvo_id=self.id
            r.confirmado_em=self.ultimo
        else:
            r.estado = ('ALVO_PERDIDO' if self.id else 'VOZ_DETECTADA' if prob>=self.cfg.limiar_vad else 'SEM_VOZ')
        return r


class PercepcaoAssincrona:
    """Uma inferencia por vez; resultados carregam pose/tempo da captura.
    Sem backlog infinito: descarta trabalho novo enquanto o worker esta ocupado.
    """
    def __init__(self,percepcao):
        self.percepcao=percepcao
        self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='voz')
        self.future=None
        self.descartadas=0

    def enviar(self,sinais,t,pos,yaw):
        if self.future is not None:
            self.descartadas+=1
            return False
        self.future=self.executor.submit(self.percepcao.processar,sinais.copy(),t,np.asarray(pos).copy(),yaw)
        return True

    def receber(self):
        if self.future is None or not self.future.done():
            return None
        future,self.future=self.future,None
        return future.result()  # erros sao visiveis; nunca converte falha em deteccao

    def close(self):
        self.executor.shutdown(wait=True,cancel_futures=True)
