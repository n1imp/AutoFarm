# AutoFarm Fishing

## Baixar e usar no Windows

1. Abra [GitHub Releases](https://github.com/n1imp/AutoFarm/releases) e baixe **AutoFarm-Windows-x64.zip** nos arquivos da versão.
2. Extraia o ZIP inteiro em uma pasta onde você possa gravar arquivos. Abra **AutoFarm.exe** e mantenha a pasta `_internal` ao lado dele. A pasta `examples/` aparece na primeira execução. Você pode editar os arquivos JSON ali e o aplicativo preserva essas edições nas próximas aberturas.
3. Em **Primeiro Plano**, abra o Roblox e clique em **Preparar e iniciar**. O AutoFarm usa a configuração selecionada, procura uma única janela do Roblox e mostra PID, HWND e executável.
4. Dê foco ao Roblox dentro do prazo em **Espera pelo foco (s)**. Durante os 15 segundos de calibração, posicione o cursor no ponto de lançamento e solte os botões do mouse. O AutoFarm valida **X** e **Y** e inicia automaticamente. Para atualizar o alvo ou recalibrar, pare e clique novamente em **Preparar e iniciar**.
5. Use **Pausar** para interromper o ciclo atual. A perda de foco também pausa a sessão. Se a GUI pedir a soltura do mouse, retorne ao Roblox. Clique em **Retomar**, devolva o foco ao jogo dentro do prazo e aguarde o próximo sinal de pesca disponível. Os totais são preservados. O **Tempo limite** inclui as pausas após a calibração. **Esc** e **Parar** encerram a sessão.
6. Aguarde **Parado** e o código `EXIT` antes de fechar o jogo. Se o resumo indicar `pending_release`, confira os botões físicos em uma superfície neutra antes de iniciar novamente. O log completo fica em `evidence/autofarm-continuous-YYYYMMDD-HHMMSS.jsonl`. A interface abre a pasta com um clique.

O AutoFarm reposiciona o cursor no ponto calibrado no momento de cada ação. As teclas comuns e a movimentação do cursor entre ações não acionam a parada. O jogo ainda recebe os cliques no ponto calibrado enquanto a sessão estiver rodando. Use **Pausar** quando precisar clicar em outro ponto ou manter o cursor longe dele.

**Continuar pescando mesmo sem receber recompensa** vem desmarcada. Marcada, a opção permite seguir após o retorno à tela pronta sem recompensa ou após o prazo de recompensa. Nesses casos, a tentativa conta para o limite de ciclos e fica fora do limite de falhas consecutivas. O próximo arremesso aguarda o sinal visual de que a vara está pronta. Desmarcada, o limite de ciclos conta as pescas com recompensa confirmada e as tentativas sem recompensa seguem o tratamento de falhas do perfil. O checkbox define esse comportamento na GUI.

O painel separa tentativas iniciadas, pescas com recompensa e tentativas sem recompensa. Cada `reward_confirmed` conta uma **Recompensa genérica** e cada `attempt_without_reward` informa se o jogo voltou ao estado pronto ou se o prazo expirou. O detector reconhece o painel de recompensa de forma genérica. O evento `summary` consolida `attempts`, `completed`, `without_reward` e `rewards`. O total `failed` inclui as tentativas sem recompensa.

Para acrescentar categorias, registre exemplos rotulados em `references/` e `assets/fishing/`, documente a origem em `manifest.json` e valide templates ou regras dentro da região de recompensa do perfil em `examples/fishing_patterns.json`. A categoria deve ser associada ao evento de recompensa confirmada, com fallback genérico nos casos ambíguos.

Em **Outros Modos**, use **Simulação** para gerar um JSONL de ações virtuais, **Replay** para analisar um vídeo local e **Diagnóstico Visual** para capturar um número limitado de quadros do monitor. Sem um arquivo de calibração, o replay usa o centro do quadro como ponto virtual. O diagnóstico salva PNGs com o recorte selecionado em uma pasta nova.

**Relatório JSONL** executa o relatório de anti-cheat. Selecione um arquivo com `case_id`, `expected_alert` e `observed_alert` em cada linha. Os logs de sessão e simulação registram seu próprio resultado no evento `summary`.

## CLI e desenvolvimento com uv

Automação local de um ciclo de pesca. O OpenCV reconhece sinais na área capturada pelo MSS. O controlador decide quando lançar, recolher e encerrar a tentativa. O modo em primeiro plano usa o botão esquerdo via Win32 `SendInput`. A simulação e o replay registram ações virtuais.

O MVP determinístico foi homologado no desktop convencional do Windows com limitações. Houve um ensaio com 20/20 ciclos concluídos e uma sessão prolongada com 174/177 tentativas concluídas até o limite de falhas. A variante estocástica tem validação offline. Seu modo nativo é experimental e segue sem aceite operacional. [Roadmap](ROADMAP.md)

### Instalação

Use CPython 3.11 de 64 bits e `uv`. A instalação validada usou `uv` 0.12.2. Os recursos nativos exigem Windows com sessão gráfica interativa desbloqueada. Instale Tcl/Tk para as bancadas de janela própria e seus testes. Execute os comandos na raiz.

```powershell
uv sync --locked --python 3.11 --no-build
uv run --locked --no-sync python -m autofarm
New-Item -ItemType Directory -Force outputs | Out-Null
```

A instalação usa PyPI ou os artefatos disponíveis no cache do `uv`. O [lockfile](uv.lock) fixa as versões e hashes. O runtime lê arquivos JSON locais e parâmetros da linha de comando. Ele dispensa conta de serviço, chaves de API e arquivo `.env`. As variáveis `AUTOFARM_TEST_*` são opcionais e habilitam ensaios específicos. Em instalações portáteis, as bancadas aceitam `TCL_LIBRARY` para indicar a pasta que contém `init.tcl`.

### Simulação e replay

```powershell
uv run --locked --no-sync python -m autofarm.fishing_agent_cli calibrate outputs/point.local.json --window 0 0 640 360 640 360 --point 320 260
uv run --locked --no-sync python -m autofarm.fishing_agent_cli simulate --window 0 0 640 360 640 360 --calibration outputs/point.local.json --config examples/fishing_agent.json --cycles 3
uv run --locked --no-sync python -m autofarm.fishing_simulation outputs/pesca-simulada
uv run --locked --no-sync python -m autofarm fishing --profile outputs/pesca-simulada/profile.json video outputs/pesca-simulada/fishing.mp4
```

O comando `calibrate` recebe a origem da área cliente, sua largura e altura e a resolução do quadro, nessa ordem. O ponto é relativo à área cliente. Recalibre após mudar o enquadramento. Use `simulate --simulation-profile stochastic --seed 35` com os demais argumentos do exemplo para repetir os sorteios offline. Use `fishing_agent_cli replay --help` para alimentar o controlador simulado com um vídeo próprio.

`python -m autofarm` também oferece `video` para ler um vídeo local e `screen` para observar o monitor sem enviar entradas. Use `--frames` antes do subcomando para limitar a leitura e consulte [os exemplos](examples) para configurar regiões ou intenções simuladas.

Para observar uma sessão manual, use um diretório novo. Informe `--crop X Y WIDTH HEIGHT` para limitar a captura e os PNGs gravados à região necessária do monitor.

```powershell
uv run --locked --no-sync python -m autofarm.fishing_live --monitor 1 --crop 0 0 640 360 --frames 8 --output outputs/observacao-01
```

### Execução nativa no Windows

Em um alvo autorizado e visível, obtenha o HWND da janela, o PID e o caminho do executável do processo proprietário. Preencha `$targetHwnd`, `$targetPid` e `$targetExe` com esses valores. Escolha e registre `$pointX` e `$pointY` em pixels, medidos do canto superior esquerdo da área cliente. Use o perfil explícito [fishing_foreground.json](examples/fishing_foreground.json). O perfil de simulação é recusado antes de o runtime vincular a janela.

```powershell
uv run --locked --no-sync python -m autofarm.fishing_foreground --hwnd $targetHwnd --pid $targetPid --exe $targetExe --point $pointX $pointY --config examples/fishing_foreground.json --patterns examples/fishing_patterns.json --cycles 1
```

Use `--continue-without-reward` ou configure `"continue_without_reward": true` no perfil para ativar a continuidade pela CLI. O padrão do perfil é `false`. A flag legada `--authorized` é opcional e serve apenas ao registro de telemetria. O runtime confere a identidade da janela e do processo, aguarda foco e exige que os botões estejam soltos. Perda de foco, mudança na geometria e rejeição da entrada interrompem novos envios. O perfil operacional usa 1050 ms de carga e 20 s para a fisgada.

Use Esc com a janela em foco ou Ctrl+C para parar. Aguarde o `summary` e confira `reason`, os contadores e `pending_release` antes de fechar o alvo. Se houver soltura pendente ou encerramento forçado sem resumo, mova o ponteiro para uma superfície neutra e confira os botões físicos. Pressione e solte fisicamente qualquer botão que tenha ficado pressionado. Revalide o alvo, o foco e o ponto antes de retomar. Guarde a telemetria em `outputs/`, pois ela pode incluir PID, HWND e caminho do executável.

Um alvo cooperante pode sinalizar seu próprio encerramento criando o arquivo indicado por `--close-request`. O arquivo deve começar ausente e o alvo deve manter a janela aberta até receber o resumo com `pending_release` vazio.

### Estrutura e manutenção

| Caminho | Conteúdo |
| --- | --- |
| [autofarm/](autofarm) | CLIs, captura, percepção, controlador e backend Windows |
| [examples/](examples) | Perfis de simulação, execução nativa, detectores e cenários |
| [assets/fishing/](assets/fishing), [manifest.json](manifest.json) | Recortes e metadados do perfil visual |
| [references/](references) | Imagens de referência das bancadas e dos testes |
| [tests/](tests) | Regressão e amostras mínimas de teste |

Ao ajustar a percepção, atualize o perfil e o manifesto juntos e rode os testes offline com amostras positivas e negativas. Para alterar dependências, atualize `pyproject.toml` e `uv.lock` juntos. Para alterar o backend nativo, valide primeiro em uma janela própria com `foreground_bench --help` ou `fishing_bench --help`. Use nomes novos para os relatórios das bancadas.

```powershell
uv run --locked --no-sync python -m pytest -m "not desktop"
uv run --locked --no-sync python -m ruff check autofarm tests
uv run --locked --no-sync python -m mypy autofarm tests
uv lock --check
```

Em uma cópia limpa, casos com capturas de campo privadas ficam pulados. Eles rodam automaticamente quando as sessões originais correspondentes estão disponíveis em `evidence/`. Os ensaios com tela e entrada real dependem da sessão interativa e das variáveis de teste indicadas nos decoradores [dos testes](tests). O diagnóstico offline e o replay funcionam com as amostras incluídas ou com imagens geradas conforme o exemplo acima.

### Gerar um release

Em Windows x64, execute na raiz com `uv` disponível. O script sincroniza o grupo de dependências de release, roda as verificações e testa o executável empacotado a partir de outra pasta.

```powershell
.\scripts\build_release.ps1
```

O ZIP fica em `dist/AutoFarm-Windows-x64.zip`. O workflow **Windows release** publica o mesmo arquivo quando uma tag `v*` chega ao GitHub ou quando é acionado manualmente com uma tag existente.
