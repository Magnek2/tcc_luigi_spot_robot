"""Parâmetros e trajetórias do controlador de passos."""
import numpy as np

RAIO_FONTE_MIN = 1.5
RAIO_FONTE_MAX = 2.5
RAIO_CHEGADA = 0.45  # baseado SOMENTE em triangulacao estimada
LIMIAR_GIRAR = np.deg2rad(16)
LIMIAR_ANDAR = np.deg2rad(7)  # histerese
TEMPO_ESTABILIZACAO = 2.0
TEMPO_TRANSICAO = 0.45
ALTURA_MINIMA = 0.34
ORDEM = ('fl', 'hr', 'fr', 'hl')
PARES = (('fl', 'hr'), ('fr', 'hl'))

# Parametros preservados dos dois controladores v4.
GIRO_PASSO = 1.15
GIRO_WZ = 0.055
GIRO_ALTURA_PE = 0.20
GIRO_TRANSFERENCIA = 0.65
GIRO_VEL_CTRL = 2.5
MARCHA_PASSO = 0.75
MARCHA_VX = 0.10
MARCHA_ALTURA_PE = 0.10
MARCHA_TRANSFERENCIA = 0.85
MARCHA_TRANSFERENCIA_MAX = 0.075
MARCHA_VEL_CTRL = 4.0
MARCHA_RAMPA = 3.0
MARCHA_CURSO_MAX = 0.15
MARCHA_FILTRO_TRANSFERENCIA = 0.12
MARCHA_FILTRO_CTRL = 0.005
MARCHA_GANHO_DIRECAO = 0.6
MARCHA_CORRECAO_YAW_MAX = np.deg2rad(5)


def suave(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3 * (10.0 - 15.0*u + 6.0*u*u)


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def sortear_fonte(rng, centro_xy):
    """Posicao uniforme na area de um anel, com direcoes em todos os quadrantes."""
    angulo = rng.uniform(-np.pi, np.pi)
    raio = np.sqrt(rng.uniform(RAIO_FONTE_MIN**2, RAIO_FONTE_MAX**2))
    return np.asarray(centro_xy, dtype=float) + raio*np.array([np.cos(angulo), np.sin(angulo)])


def yaw_atual(data, base_id):
    R = data.xmat[base_id].reshape(3, 3)
    return np.arctan2(R[1, 0], R[0, 0])


def pe_mundo(data, info):
    b = info['body']
    return data.xpos[b].copy() + data.xmat[b].reshape(3, 3) @ info['local']


class Triangulador:
    """Estima fonte por intersecao de retas de visada, sem verdade de terreno."""
    def __init__(self):
        self.medidas = []
        self.estimativa = None
        self.residuo = float('inf')

    def distancia(self, pos):
        if self.estimativa is None or self.residuo > .25:
            return None
        return float(np.linalg.norm(self.estimativa-np.asarray(pos)))


class ControladorPassos:
    marcha_vx = MARCHA_VX
    marcha_rampa = MARCHA_RAMPA
    marcha_curso_max = MARCHA_CURSO_MAX

    def __init__(self, model, data, ik, base_id):
        self.model, self.data, self.ik, self.base_id = model, data, ik, base_id
        self.dt = model.opt.timestep
        self.home_ctrl = data.ctrl.copy()
        self.ctrl_prev = self.home_ctrl.copy()
        self.z_ref = None
        self.z_pes_ref = None
        self.modo = None
        self.inicio = 0.0
        self.anchors = {}
        self.ciclo_atual = -1
        self.passo_atual = -1
        self.swing_inicio = None
        self.swing_alvo = None
        self.transferencia = np.zeros(2)
        self.origem = None
        self.yaw_inicio = 0.0
        self.sentido = 1.0

    def iniciar(self, modo, t, sentido=1.0):
        """Inicia um novo bloco de passos, preservando estado fisico atual."""
        self.modo = modo
        self.inicio = t
        self.sentido = float(np.sign(sentido)) or 1.0
        self.ciclo_atual = -1
        self.passo_atual = -1
        self.swing_inicio = None
        self.swing_alvo = None
        self.transferencia[:] = 0.0
        self.anchors = {p: pe_mundo(self.data, self.ik.pernas[p]) for p in ORDEM}
        if self.z_ref is None:
            self.z_ref = float(self.data.xpos[self.base_id, 2])
            self.z_pes_ref = {p: float(self.anchors[p][2]) for p in ORDEM}
        for p in ORDEM:
            self.anchors[p][2] = self.z_pes_ref[p]
        self.origem = self.data.xpos[self.base_id].copy()
        self.origem[2] = self.z_ref
        self.yaw_inicio = yaw_atual(self.data, self.base_id)
        print(f'>>> MODO {modo}, t={t:.1f}s, sentido={self.sentido:+.0f}')

    def comando_ik(self, objetivos, base_des, yaw_des, vel_ctrl, filtro=None):
        ctrl = self.home_ctrl.copy()
        Rdes = rotz(yaw_des)
        for p in ORDEM:
            info = self.ik.pernas[p]
            alvo_local = Rdes.T @ (objetivos[p] - base_des)
            ids = info['actuators']
            ctrl[ids] = self.ik.resolver(p, alvo_local, self.ctrl_prev[ids].copy())
        if filtro is not None:
            ctrl = self.ctrl_prev + (-np.expm1(-self.dt/filtro)) * (ctrl-self.ctrl_prev)
        ctrl = np.clip(ctrl, self.ctrl_prev - vel_ctrl*self.dt,
                       self.ctrl_prev + vel_ctrl*self.dt)
        ctrl = np.clip(ctrl, self.model.actuator_ctrlrange[:, 0],
                       self.model.actuator_ctrlrange[:, 1])
        if not np.all(np.isfinite(ctrl)):
            raise FloatingPointError('IK produziu controles nao finitos')
        self.ctrl_prev = ctrl.copy()
        return ctrl

    def ciclo_duracao(self):
        return 4*GIRO_PASSO if self.modo == 'GIRAR' else 2*MARCHA_PASSO

    def pode_trocar(self, t):
        if self.modo not in ('GIRAR', 'ANDAR'):
            return True
        tau = max(0.0, t-self.inicio)
        ciclo = self.ciclo_duracao()
        # Troca apenas ao final de ciclo completo (todos os pes no chao).
        return tau >= ciclo and tau % ciclo < self.dt*1.5

    def pose_marcha(self, tau):
        rampa = self.marcha_rampa
        u = min(max(tau / rampa, 0.0), 1.0)
        tempo = (rampa * (u**6 - 3*u**5 + 2.5*u**4)
                 if tau < rampa else tau - rampa/2)
        ciclo = 2*MARCHA_PASSO
        vx = min(self.marcha_vx, self.marcha_curso_max/ciclo)
        base = self.origem.copy()
        base[:2] += rotz(self.yaw_inicio)[:2, :2] @ np.array([vx*tempo, 0.0])
        return base, self.yaw_inicio

    def passo_giro(self, t):
        tau = t-self.inicio
        ciclo_t = 4*GIRO_PASSO
        n_ciclo = int(tau/ciclo_t)
        if n_ciclo != self.ciclo_atual:
            self.anchors = {p: pe_mundo(self.data, self.ik.pernas[p]) for p in ORDEM}
            for p in ORDEM:
                self.anchors[p][2] = self.z_pes_ref[p]
            self.origem = self.data.xpos[self.base_id].copy()
            self.origem[2] = self.z_ref
            self.yaw_inicio = yaw_atual(self.data, self.base_id)
            self.ciclo_atual = n_ciclo
            self.passo_atual = -1
        t_ciclo = tau % ciclo_t
        indice = min(int(t_ciclo/GIRO_PASSO), 3)
        perna = ORDEM[indice]
        u = (t_ciclo % GIRO_PASSO)/GIRO_PASSO
        delta_yaw = np.clip(self.sentido*GIRO_WZ*ciclo_t, -0.25, 0.25)
        progressao = suave(t_ciclo/ciclo_t)
        yaw_des = self.yaw_inicio + progressao*delta_yaw
        base_nominal = self.origem.copy()
        base_nominal[2] = self.z_ref
        apoios = [p for p in ORDEM if p != perna]
        centro_suporte = np.mean([self.anchors[p][:2] for p in apoios], axis=0)
        centro_pes = np.mean([self.anchors[p][:2] for p in ORDEM], axis=0)
        deslocamento = GIRO_TRANSFERENCIA*(centro_suporte-centro_pes)
        norma = np.linalg.norm(deslocamento)
        if norma > 0.075:
            deslocamento *= 0.075/norma
        if u < 0.30:
            peso = suave(u/0.30)
        elif u < 0.75:
            peso = 1.0
        else:
            peso = 1.0-suave((u-0.75)/0.25)
        base_des = base_nominal.copy()
        base_des[:2] += peso*deslocamento
        alvo_pe = self.origem + rotz(self.yaw_inicio+delta_yaw) @ self.ik.pernas[perna]['home']
        alvo_pe[2] = self.z_pes_ref[perna]
        objetivos = {p: self.anchors[p].copy() for p in ORDEM}
        if indice != self.passo_atual:
            self.passo_atual = indice
            self.swing_inicio = self.anchors[perna].copy()
        if 0.30 <= u < 0.75:
            s = (u-0.30)/0.45
            objetivos[perna] = (1-suave(s))*self.swing_inicio + suave(s)*alvo_pe
            objetivos[perna][2] += GIRO_ALTURA_PE*64*s**3*(1-s)**3
        elif u >= 0.75:
            self.anchors[perna] = alvo_pe.copy()
            objetivos[perna] = alvo_pe.copy()
        return self.comando_ik(objetivos, base_des, yaw_des, GIRO_VEL_CTRL)

    def passo_marcha(self, t):
        tau = t-self.inicio
        ciclo_t = 2*MARCHA_PASSO
        n_ciclo = int(tau/ciclo_t)
        if n_ciclo != self.ciclo_atual:
            self.ciclo_atual = n_ciclo
            self.passo_atual = -1
        t_ciclo = tau % ciclo_t
        indice = min(int(t_ciclo/MARCHA_PASSO), 1)
        par = PARES[indice]
        u = (t_ciclo % MARCHA_PASSO)/MARCHA_PASSO
        base_nominal, yaw_des = self.pose_marcha(tau)
        base_nominal[2] = self.z_ref
        apoios = [p for p in ORDEM if p not in par]
        centro_suporte = np.mean([self.anchors[p][:2] for p in apoios], axis=0)
        centro_pes = np.mean([self.anchors[p][:2] for p in ORDEM], axis=0)
        deslocamento = MARCHA_TRANSFERENCIA*(centro_suporte-centro_pes)
        norma = np.linalg.norm(deslocamento)
        if norma > MARCHA_TRANSFERENCIA_MAX:
            deslocamento *= MARCHA_TRANSFERENCIA_MAX/norma
        if u < 0.35:
            peso = suave(u/0.35)
        elif u < 0.80:
            peso = 1.0
        else:
            peso = 1.0-suave((u-0.80)/0.20)
        alpha = -np.expm1(-self.dt/MARCHA_FILTRO_TRANSFERENCIA)
        self.transferencia += alpha*(peso*deslocamento-self.transferencia)
        base_des = base_nominal.copy()
        base_des[:2] += self.transferencia
        if indice != self.passo_atual:
            self.passo_atual = indice
            self.swing_inicio = {p: self.anchors[p].copy() for p in par}
            futuro, yaw_futuro = self.pose_marcha((2*n_ciclo+indice+1.5)*MARCHA_PASSO)
            self.swing_alvo = {}
            for p in par:
                self.swing_alvo[p] = futuro + rotz(yaw_futuro) @ self.ik.pernas[p]['home']
                self.swing_alvo[p][2] = self.z_pes_ref[p]
        objetivos = {p: self.anchors[p].copy() for p in ORDEM}
        if 0.15 <= u < 0.85:
            s = (u-0.15)/0.70
            for p in par:
                objetivos[p] = (1-suave(s))*self.swing_inicio[p] + suave(s)*self.swing_alvo[p]
                objetivos[p][2] += MARCHA_ALTURA_PE*(suave(s/0.5) if s < 0.5 else 1-suave((s-0.5)/0.5))
        elif u >= 0.85:
            for p in par:
                objetivos[p] = self.swing_alvo[p].copy()
                self.anchors[p] = self.swing_alvo[p].copy()
        yaw_real = yaw_atual(self.data, self.base_id)
        erro_yaw = wrap(yaw_des-yaw_real)
        correcao_yaw = np.clip(MARCHA_GANHO_DIRECAO*erro_yaw,
                               -MARCHA_CORRECAO_YAW_MAX, MARCHA_CORRECAO_YAW_MAX)
        return self.comando_ik(objetivos, base_des, yaw_des+correcao_yaw,
                               MARCHA_VEL_CTRL, MARCHA_FILTRO_CTRL)

    def comando(self, t):
        if self.modo == 'GIRAR':
            return self.passo_giro(t)
        if self.modo == 'ANDAR':
            return self.passo_marcha(t)
        return self.ctrl_prev.copy()
