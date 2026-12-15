# Roadmap do AutoFarm

## Entregue

- Captura local com MSS, replay de vídeo e imagens e reconhecimento visual com OpenCV.
- Controlador com calibração de lançamento, confirmação visual, contagem de ciclos e parada.
- MVP determinístico homologado com limitações no desktop convencional do Windows. O registro histórico teve 20/20 ciclos em um ensaio e 174/177 tentativas concluídas na sessão prolongada, encerrada pelo limite de falhas.
- Bancadas de janelas próprias, testes de regressão e simulação com relógio virtual.

## Em aberto

- O perfil estocástico foi validado offline. A CLI nativa possui a opção experimental `--stochastic`, cuja integração operacional segue sem aceite.
- O runtime em desktop isolado ficou fora do aceite após rejeição de `SendInput`. Encerramento forçado durante um pressionamento ainda pode exigir soltura manual.
- Expansão para outros cenários e escalas, seleção automática do ponto e execução em segundo plano seguem pendentes. Combate, navegação, hotbar e inventário têm apenas contratos e exemplos históricos de simulação.

As capturas e os registros brutos de homologação ficam em `evidence/` na máquina de trabalho. A regressão usa os arquivos de referência e as amostras sintéticas incluídas no projeto. Consulte o [README](README.md) para executar.
