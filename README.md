# Spot V5

Simulação de um robô quadrúpede no MuJoCo com navegação em direção à voz, terreno irregular, desvio de obstáculos e recuperação de equilíbrio.

## Abrir no Windows

1. Abra a pasta `Spot_V5` no Explorador de Arquivos.
2. Dê duplo clique em [INICIAR_ROBO.bat](INICIAR_ROBO.bat).
3. Feche a janela do MuJoCo para encerrar a simulação.

Na instalação atual, o launcher encontra o ambiente `tcc` da pasta pai. Em outro computador, copie a pasta `Spot_V5` inteira, instale o Python 3.13 com o launcher `py` e execute [INSTALAR_DEPENDENCIAS.bat](INSTALAR_DEPENDENCIAS.bat) uma vez com acesso à internet. O instalador cria o ambiente `.venv` dentro da pasta. Depois, abra `INICIAR_ROBO.bat`.

## Usar pelo terminal

Abra o PowerShell na pasta `Spot_V5` ou entre nela com `cd`. Na instalação atual, o caminho é `E:\TCC\Spot_V5`.

```powershell
cd E:\TCC\Spot_V5
.\INICIAR_ROBO.bat
```

Para listar as opções disponíveis:

```powershell
.\INICIAR_ROBO.bat --help
```

Com o ambiente local `.venv`, o comando Python equivalente é:

```powershell
.\.venv\Scripts\python.exe -m runner
```

## Exemplos de simulação

**Posicionar a fonte de voz.** As coordenadas XY são dadas em metros.

```powershell
.\INICIAR_ROBO.bat --pos-voz 2 1.9 --seed-fonte 1
```

**Executar sem janela e gravar um log.** A duração é dada em segundos simulados. O log inclui pose, estado de navegação e estimativas acústicas.

```powershell
.\INICIAR_ROBO.bat --sem-visualizador --duracao 45 --seed-teste 1 --log-json resultado_v5.jsonl
```

**Testar o terreno sem empurrões aleatórios.** O relevo padrão tem altura máxima de 0,06 m. Use `--altura-terreno 0.10` para testar até 0,10 m.

```powershell
.\INICIAR_ROBO.bat --sem-empurroes-aleatorios
```

**Aplicar um empurrão controlado.** Neste exemplo, o pulso lateral de 60 N começa aos 6,3 s e dura 0,15 s.

```powershell
.\INICIAR_ROBO.bat --sem-empurroes-aleatorios --empurrao 6.3 60 0.15
```

**Testar ruído e deriva na pose ou efeitos acústicos no ambiente.** Os dois modos podem ser ativados juntos.

```powershell
.\INICIAR_ROBO.bat --pose-incerta
.\INICIAR_ROBO.bat --acustica-ambiente
```

Para comparar estratégias, use `--sem-trote-curvo` para voltar ao giro separado, `--sem-exploracao-acustica` para desligar o zigue-zague ou `--beamforming das` e `--beamforming lcmv` para testar outros filtros. O método padrão é MVDR.

## Escutar as fontes e trocar os áudios

A percepção usa os sinais dos microfones simulados mesmo com a reprodução desligada. Para ouvir a mistura no computador, abra [simulacao/executar.py](simulacao/executar.py), procure `ESCUTAR_SOM` e atribua `True`. Depois, execute com o visualizador aberto:

```powershell
.\INICIAR_ROBO.bat --volume 0.5
```

Para usar outro arquivo de voz, coloque o WAV na pasta e indique o nome. Use aspas quando o caminho contiver espaços.

```powershell
.\INICIAR_ROBO.bat --wav-voz "minha voz.wav"
```

As opções `--wav-motor` e `--wav-sirene` fazem o mesmo para as demais fontes.

## Onde editar o código

| Arquivo | Responsabilidade |
|---|---|
| [runner/v5.py](runner/v5.py) | Entrada da simulação |
| [simulacao/config.py](simulacao/config.py) | Argumentos e valores padrão |
| [simulacao/navegacao.py](simulacao/navegacao.py) | Chegada, zigue-zague e desvio de obstáculos |
| [simulacao/locomocao.py](simulacao/locomocao.py) | Marcha e ajuste dos passos ao terreno |
| [simulacao/perturbacoes.py](simulacao/perturbacoes.py) | Empurrões aleatórios |
| [simulacao/sensores](simulacao/sensores) | Percepção acústica e erros de pose |

Se o launcher indicar que o ambiente Python está ausente, execute o instalador. Se a janela fechar após o tempo indicado em `--duracao`, a simulação atingiu o limite configurado. Para mantê-la aberta até fechar o visualizador, execute sem esse argumento.
