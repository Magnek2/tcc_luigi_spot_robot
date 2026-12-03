"""Argumentos e valores padrão do cenário v5."""
import numpy as np


def configurar_argumentos(parser):
    parser.description = 'Spot v5 com terreno irregular, desvio de obstaculos e empurroes.'
    parser.set_defaults(duracao=None, seed_fonte=1, manutencao_alvo=30 * 60)
    parser.add_argument('--seed-teste', type=int, default=1,
                        help='Semente do relevo e dos empurroes (padrao: 1)')
    parser.add_argument('--altura-terreno', type=float, default=.06,
                        help='Altura maxima do relevo em metros (padrao: 0.06)')
    parser.add_argument('--forca-aleatoria', type=float, nargs=2, default=(25, 60),
                        metavar=('MIN_N', 'MAX_N'),
                        help='Faixa de forcas horizontais em newtons (padrao: 25 60)')
    parser.add_argument('--sem-empurroes-aleatorios', action='store_true',
                        help='Permite testar o terreno sem os empurroes programados')
    parser.add_argument('--sem-trote-curvo', action='store_true',
                        help='Usa a politica anterior de giro separado para comparacao')
    parser.add_argument('--sem-exploracao-acustica', action='store_true',
                        help='Desativa o zigue-zague para comparar a triangulacao')
    parser.add_argument('--acustica-ambiente', action='store_true',
                        help='Simula reflexoes, efeito do chassi e ruido proprio')
    parser.add_argument('--pose-incerta', action='store_true',
                        help='Injeta erro de IMU e odometria na pose planar do navegador')
    parser.add_argument('--ruido-posicao', type=float, default=.015, help='Ruido por eixo em metros')
    parser.add_argument('--ruido-yaw', type=float, default=.8, help='Ruido angular em graus')
    parser.add_argument('--deriva-posicao', type=float, default=.008, help='Deriva por eixo em m/raiz(s)')
    parser.add_argument('--deriva-yaw', type=float, default=.35, help='Deriva angular em graus/raiz(s)')
    parser.add_argument('--reflexao', type=float, default=.25,
                        help='Ganho de amplitude de uma reflexao de parede (0 a 1)')
    parser.add_argument('--sombra-chassi', type=float, default=.18,
                        help='Fracao maxima atenuada no caminho direto (0 a 1)')
    parser.add_argument('--ruido-atuadores', type=float, default=.05,
                        help='Escala do ruido sintetico dos atuadores (0 ou maior)')

def validar_argumentos(parser, args):
    erros_pose = np.array([args.ruido_posicao, args.ruido_yaw, args.deriva_posicao, args.deriva_yaw])
    if not np.all(np.isfinite(erros_pose)) or np.any(erros_pose < 0):
        parser.error('Os valores de ruido e deriva da pose devem ser finitos e nao negativos')
    reflexao, sombra, ego = args.reflexao, args.sombra_chassi, args.ruido_atuadores
    if not np.all(np.isfinite([reflexao, sombra, ego])) or not (0 <= reflexao <= 1 and 0 <= sombra <= 1 and ego >= 0):
        parser.error('Reflexao e sombra devem estar entre 0 e 1, com ruido nao negativo')
    if args.duracao is None:
        args.duracao = 45 if args.sem_visualizador else 0
    if args.pos_voz is None:
        args.pos_voz = (3.0, 0.0)
    if args.seed_teste < 0:
        parser.error('--seed-teste deve ser nao negativa')
    if not np.isfinite(args.altura_terreno) or args.altura_terreno < 0:
        parser.error('--altura-terreno deve ser finita e nao negativa')
    minima, maxima = args.forca_aleatoria
    if not np.all(np.isfinite(args.forca_aleatoria)) or not 0 < minima <= maxima:
        parser.error('--forca-aleatoria exige 0 < MIN_N <= MAX_N')
