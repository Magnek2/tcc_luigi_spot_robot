"""Geometria MuJoCo e acustica 2D da v4; nenhuma fonte real entra na percepcao.
Sites mundiais alimentam a propagacao. Projecoes XY centradas no array e
expressas no yaw da captura alimentam SRP e beamforming, inclusive sob roll/pitch.
"""
from threading import Lock
from itertools import combinations
import time
import numpy as np
import mujoco
from scipy.signal import stft, istft
from .audio_base import (
    FS,C,Configuracao,FonteAcustica,SileroVAD,Candidato,LeituraVoz,
    RastreadorVoz,wrap,PropagacaoAcusticaMultipla as PropagacaoBase,
    PercepcaoAssincrona as WorkerBase,
)

NOMES_MICROFONES=tuple(f'microfone_{i}' for i in range(1,5))


def ids_microfones(model):
    ids=[]
    tronco=model.body('body').id
    for nome in NOMES_MICROFONES:
        site_id=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,nome)
        if site_id<0:
            raise ValueError(f'Site {nome} ausente: carregue scene_microfones_v4.xml')
        if model.site_bodyid[site_id]!=tronco:
            raise ValueError(f'Site {nome} deve estar fixado diretamente ao tronco body')
        ids.append(site_id)
    if len(set(ids))!=4:
        raise ValueError('IDs dos quatro microfones devem ser distintos')
    return np.asarray(ids,dtype=int)


def obter_posicoes_microfones(model,data):
    """XYZ no mundo, na ordem 1,2,3,4; chamar apos mj_forward/mj_step."""
    return data.site_xpos[ids_microfones(model)].copy()


class MicrofonesMuJoCo:
    """Cache de IDs e snapshot seguro para a thread de escuta, sem ler MjData nela."""
    def __init__(self,model,data):
        self.ids=ids_microfones(model)
        self._lock=Lock()
        self.atualizar(data)

    def atualizar(self,data):
        posicoes=data.site_xpos[self.ids].copy()
        if not np.all(np.isfinite(posicoes)):
            raise ValueError('Posicoes dos microfones nao finitas')
        with self._lock:
            self._posicoes=posicoes
        return posicoes

    def posicoes(self):
        with self._lock:
            return self._posicoes.copy()


def geometria_horizontal(microfones_mundo,yaw):
    """(K,4,3) ou (4,3) -> projecao centrada (K,4,2) no yaw da captura.

    Usa site_xpos completo: inclinacao nao e aproximada por Rz aplicada ao XML.
    Centrar remove apenas translacao comum; conserva todos os vetores de pares.
    """
    xyz=np.asarray(microfones_mundo,dtype=float)
    if xyz.shape[-2:]!=(4,3) or not np.all(np.isfinite(xyz)):
        raise ValueError('Esperadas posicoes mundiais finitas (...,4,3)')
    xy=xyz[...,:2]
    centrado=xy-xy.mean(axis=-2,keepdims=True)
    c,s=np.cos(yaw),np.sin(yaw)
    return centrado @ np.array([[c,-s],[s,c]])


class PropagacaoAcusticaMultipla(PropagacaoBase):
    def __init__(self,fontes,seed=11,ruido=.002,leitor_microfones=None):
        super().__init__(fontes,seed,ruido)
        self._leitor_microfones=leitor_microfones

    def capturar_bruto(self,t,pos_xy,yaw,n_amostras,microfones_mundo=None):
        # pos_xy/yaw permanecem na assinatura para a escuta; nao reconstruem o array.
        if microfones_mundo is None:
            if self._leitor_microfones is None:
                raise ValueError('V4 exige site_xpos da captura; nao ha fallback para MICS fixo')
            microfones_mundo=self._leitor_microfones()
        mics=np.asarray(microfones_mundo,dtype=float)
        if mics.shape!=(4,3) or not np.all(np.isfinite(mics)):
            raise ValueError('Microfones mundiais devem ter shape (4,3) e ser finitos')
        tempos=float(t)+np.arange(n_amostras)/FS
        canais=np.zeros((4,n_amostras))
        for fonte in self.fontes:
            for i,mic in enumerate(mics):
                # Distancia horizontal: modelo 2D deliberadamente preservado.
                r=float(np.linalg.norm(fonte.xy-mic[:2]))
                indices=np.mod((tempos-r/C)*FS,len(fonte.audio))
                i0=indices.astype(np.int64); frac=indices-i0
                x=(1-frac)*fonte.audio[i0]+frac*fonte.audio[(i0+1)%len(fonte.audio)]
                canais[i]+=fonte.ganho/max(r,.5)*x
        canais+=self.rng.normal(0,self.ruido,canais.shape)
        return canais


class SRPPHAT:
    def __init__(self,resolucao_graus=2,max_candidatos=4):
        self.angulos=np.deg2rad(np.arange(-180,180,resolucao_graus))
        self.pares=list(combinations(range(4),2))
        self.max_candidatos=max_candidatos
        self.espectro=np.zeros(len(self.angulos))

    def localizar(self,sinais,microfones):
        mics=np.asarray(microfones)
        if mics.shape!=(4,2): raise ValueError('Geometria SRP deve ser (4,2) no referencial yaw')
        n=1<<(2*sinais.shape[1]-1).bit_length()
        X=np.fft.rfft((sinais-sinais.mean(axis=1,keepdims=True))*np.hanning(sinais.shape[1]),n,axis=1)
        f=np.fft.rfftfreq(n,1/FS); banda=(f>=350)&(f<=3500)
        u=np.column_stack([np.cos(self.angulos),np.sin(self.angulos)])
        scores=np.zeros(len(u))
        for i,j in self.pares:
            cross=X[i]*X[j].conj(); phat=np.zeros_like(cross)
            phat[banda]=cross[banda]/(np.abs(cross[banda])+1e-12)
            corr=np.fft.irfft(phat,n*8)
            taus=-(mics[i]-mics[j]) @ u.T/C
            amostras=np.mod(taus*FS*8,n*8)
            idx=amostras.astype(int); frac=amostras-idx
            scores+=(1-frac)*corr[idx%(n*8)]+frac*corr[(idx+1)%(n*8)]
        self.espectro=scores.copy()
        amplitude=max(float(scores.max()-scores.min()),1e-12)
        normalizado=(scores-scores.min())/amplitude
        locais=np.where((scores>=np.roll(scores,1))&(scores>np.roll(scores,-1)))[0]
        escolhidos=[]
        for k in sorted(locais,key=lambda k:scores[k],reverse=True):
            ang=float(self.angulos[k])
            if normalizado[k]<.25 or any(abs(wrap(ang-c.angulo))<np.deg2rad(20) for c in escolhidos): continue
            a,b,c=scores[(k-1)%len(scores)],scores[k],scores[(k+1)%len(scores)]
            desloc=float(np.clip(.5*(a-c)/(a-2*b+c+1e-12),-.5,.5))
            passo=self.angulos[1]-self.angulos[0]
            qualidade=float(np.clip((scores[k]-scores.mean())/amplitude,0,1))
            escolhidos.append(Candidato(wrap(ang+desloc*passo),qualidade))
            if len(escolhidos)>=self.max_candidatos: break
        return escolhidos


def beamformar(sinais,angulo,microfones,outras=(),metodo='mvdr',carga=.03, *, voz_referencia=None):
    """STFT com steering atualizado por bloco de geometria, em um unico yaw.

    Cada bloco foi gerado com um snapshot proprio de site_xpos. O historico
    evita usar a geometria do ultimo frame sobre o segundo inteiro de audio.
    """
    geometria=np.asarray(microfones,dtype=float)
    if geometria.ndim==2: geometria=geometria[None,:,:]
    if geometria.shape[1:]!=(4,2): raise ValueError('Geometria de beamforming invalida')
    f,tempos,Z=stft(sinais,fs=FS,nperseg=1024,noverlap=768,axis=1)
    X=Z.transpose(1,0,2)
    duracao=sinais.shape[1]/FS
    segmentos=np.clip((tempos/duracao*len(geometria)).astype(int),0,len(geometria)-1)
    Y=np.zeros((len(f),X.shape[2]),complex)
    if voz_referencia is not None:
        if np.shape(voz_referencia) != np.shape(sinais):
            raise ValueError('A referencia vocal deve ter o mesmo formato da mistura')
        _, _, voz_stft = stft(voz_referencia,fs=FS,nperseg=1024,noverlap=768,axis=1)
        V = voz_stft.transpose(1,0,2)
        Y_voz = np.zeros_like(Y)
    for k,mics in enumerate(geometria):
        selecao=np.flatnonzero(segmentos==k)
        if not len(selecao): continue
        Xk=X[:,:,selecao]
        tau=-mics @ np.array([np.cos(angulo),np.sin(angulo)])/C
        a=np.exp(-2j*np.pi*f[:,None]*tau)
        if metodo=='mvdr':
            R=np.einsum('fmt,fnt->fmn',Xk,Xk.conj())/Xk.shape[2]
            potencia=np.trace(R,axis1=1,axis2=2).real/4
            R+=(carga*potencia+1e-9)[:,None,None]*np.eye(4)[None,:,:]
            w=np.linalg.solve(R,a[:,:,None])[:,:,0]
            w/=(np.sum(a.conj()*w,axis=1)+1e-12)[:,None]
        elif metodo=='das':
            w=a/4
        elif metodo=='lcmv':
            angulos=[angulo]+[v for v in outras if abs(wrap(v-angulo))>np.deg2rad(20)][:2]
            direcoes=np.array([[np.cos(v),np.sin(v)] for v in angulos])
            taus=-mics @ direcoes.T/C
            A=np.exp(-2j*np.pi*f[:,None,None]*taus[None,:,:])
            AH=A.conj().transpose(0,2,1)
            H=AH@A+carga*np.eye(len(angulos))[None,:,:]
            alvo=np.zeros((len(f),len(angulos),1),complex); alvo[:,0,0]=1
            w=(A@np.linalg.solve(H,alvo))[:,:,0]
            resposta=np.sum(w.conj()*a,axis=1).conj()
            w/=np.where(abs(resposta)>.05,resposta,1)[:,None]
            w/=np.maximum(np.linalg.norm(w,axis=1)/3,1)[:,None]
        else: raise ValueError('Metodo de beamforming invalido')
        Y[:,selecao]=np.einsum('fm,fmt->ft',w.conj(),Xk)
        if voz_referencia is not None:
            Y_voz[:,selecao]=np.einsum('fm,fmt->ft',w.conj(),V[:,:,selecao])
    Y[(f<150)|(f>6000)]=0
    _,y=istft(Y,fs=FS,nperseg=1024,noverlap=768)
    if voz_referencia is not None:
        Y_voz[(f<150)|(f>6000)]=0
        _, voz=istft(Y_voz,fs=FS,nperseg=1024,noverlap=768)
        return y[:sinais.shape[1]], voz[:sinais.shape[1]]
    return y[:sinais.shape[1]]


class PercepcaoVocal:
    def __init__(self,cfg=None,vad=None):
        self.cfg = cfg or Configuracao()
        self.vad = vad or SileroVAD()
        self.rastreador = RastreadorVoz(self.cfg)
        self.srp=SRPPHAT(self.cfg.resolucao_graus,self.cfg.max_candidatos)

    def processar(self,sinais,t,pos,yaw,microfones_mundo):
        tic=time.perf_counter()
        sinais=np.asarray(sinais,dtype=float)
        if sinais.shape[0]!=4 or not np.all(np.isfinite(sinais)):
            raise ValueError('Esperados quatro canais finitos')
        geometria=geometria_horizontal(microfones_mundo,yaw)
        if geometria.ndim==2: geometria=geometria[None,:,:]
        recentes=sinais[:,-int(self.cfg.intervalo*FS):]
        self.tempos_etapas = {}
        self.direcao_selecionada = None
        if np.sqrt(np.mean(recentes**2))<.003:
            r=self.rastreador.atualizar(t,pos,yaw,None,0,[])
        else:
            inicio=time.perf_counter()
            candidatos=self.srp.localizar(recentes,geometria[-1])
            fim_srp=time.perf_counter()
            angulos=[c.angulo for c in candidatos]
            beams=[beamformar(sinais,c.angulo,geometria,angulos,self.cfg.beamforming,self.cfg.carga_lcmv) for c in candidatos]
            fim_beam=time.perf_counter()
            probs=self.vad.probabilidades(np.asarray([sinais[0]]+beams))
            fim_vad=time.perf_counter()
            self.tempos_etapas = dict(srp=1000*(fim_srp-inicio), beamforming=1000*(fim_beam-fim_srp),
                                     vad=1000*(fim_vad-fim_beam))
            for c,p in zip(candidatos,probs[1:]): c.voz=float(p)
            ordem=sorted(candidatos,key=lambda c:c.voz,reverse=True)
            melhor=ordem[0] if ordem else None
            if len(ordem)>1 and ordem[0].voz-ordem[1].voz<self.cfg.margem_vad:
                ang=self.rastreador.angulo
                proximos=[c for c in ordem if ang is not None and abs(wrap(yaw+c.angulo-ang))<np.deg2rad(self.cfg.salto_graus)]
                melhor=proximos[0] if proximos else None
            r=self.rastreador.atualizar(t,pos,yaw,melhor,float(max(probs)),candidatos)
            self.direcao_selecionada = None if melhor is None else melhor.angulo
            if melhor is None and float(max(probs))>=self.cfg.limiar_vad:
                r.diagnostico='direcao_vocal_ambigua'
        r.processamento_ms=(time.perf_counter()-tic)*1000
        return r


class PercepcaoAssincrona(WorkerBase):
    def enviar(self,sinais,t,pos,yaw,microfones_mundo):
        if self.future is not None:
            self.descartadas+=1
            return False
        self.future=self.executor.submit(self.percepcao.processar,sinais.copy(),t,
                                         np.asarray(pos).copy(),yaw,np.asarray(microfones_mundo).copy())
        return True
