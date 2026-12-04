<<<<<<< HEAD
# Documentação Completa do Projeto: Agente de Voz e Seguimento Visual em Tempo Real (Raspberry Pi 5)

## Resumo Executivo

Este documento apresenta a especificação técnica, arquitetura, procedimentos de instalação, configuração, execução, validação e manutenção do **Agente de Voz e Seguimento Visual em Tempo Real**, desenvolvido para operar localmente no **Raspberry Pi 5**. O sistema integra reconhecimento de fala (`faster-whisper`), geração de respostas em modelo de linguagem local (`Ollama` com `llama3.2:3b`), síntese vocal (`Piper TTS`) e uma interface visual animada em **HTML5 Canvas** com estilo *Minions*, sincronizada em tempo real com a deteção de movimento da câmara USB via **WebSockets**.

---

## 1. Requisitos de Hardware e Ambiente

* **Unidade de processamento:** Raspberry Pi 5 (sistema operativo de 64 bits recomendado).
* **Periférico de captura de vídeo e áudio:** Logitech Webcam C930e:
  * Vídeo: `/dev/video8` (`INDICE_CAMARA = 8`)
  * Microfone: `plughw:2,0`
* **Saída de áudio:** HDMI (`plughw:1,0`).
* **Ambiente software:** Terminal Linux com acesso a `sudo`, ambiente virtual Python em `~/agente-env` e diretório do projeto em `~/agente-olhos`.

---

## 2. Arquitetura do Sistema

O projeto adota uma arquitetura modular baseada em processos independentes que comunicam através de um servidor WebSocket central (`ws://localhost:8765`), evitando bloqueios entre visão computacional, processamento de linguagem, síntese de fala e interface gráfica.

```text
+-----------------------+        WebSocket (:8765)        +-----------------------+
|     tracker_usb.py    | --------------------------------> |                       |
| (Câmara C930e /       |     coordenadas (x, y)          |   servidor_olhos.py   |
|  Deteção Movimento)   |                                 | (Relay / Estados UI)  |
+-----------------------+                                 +-----------+-----------+
                                                                      |
+-----------------------+                                             | Broadcast
|     agente_voz.py     | --------------------------------------------+
| (arecord -> Whisper   |   estados: espera, ouvindo,                |
|  -> Ollama -> Piper)  |   pensando, falando, piscar                 v
                                                           +-----------------------+
                                                           |      index.html       |
                                                           | (Canvas Minions / UI) |
                                                           +-----------------------+
```

### 2.1 Descrição dos Componentes

* **`servidor_olhos.py`**: Servidor WebSocket assíncrono na porta `8765`. Recebe mensagens JSON (coordenadas `x`, `y` e estados do agente) e retransmite aos clientes ligados.
* **`tracker_usb.py`**: Captura frames da câmara em `/dev/video8` (`CAP_V4L2`, `BUFFERSIZE=1`), redimensiona para `320x240` para reduzir carga na CPU, aplica suavização de movimento (`cv2.absdiff`, limiarização, dilatação e contornos), suaviza exponencialmente (`ALPHA`) e publica coordenadas normalizadas (`-1.0` a `1.0`).
* **`agente_voz.py`**: Implementa o ciclo conversacional por voz:
  * Captura de áudio pelo microfone USB (`plughw:2,0`) via `arecord` e análise de energia RMS com `numpy` e `wave` (sem dependência de `PyAV`).
  * Transcrição em português com `faster-whisper` (`tiny`, `int8`).
  * Geração de respostas objetivas via API local do Ollama (`llama3.2:3b`, `temperature: 0.25`, `num_predict: 65`, `keep_alive: 30m`), com filtragem de entradas curtas/ruidosas e limpeza de formatação.
  * Síntese de voz com `Piper` (`pt_BR-faber-medium.onnx`) e reprodução via `aplay` (`plughw:1,0`).
* **`index.html`**: Interface visual em HTML5 Canvas servida via HTTP (porta `8080`). Desenha olhos no estilo *Minions* (aros metálicos, rebites, íris e pupila animadas, piscar automático/manual e respostas visuais por estado), com seguimento orientado exclusivamente pelos dados da câmara (movimento pelo cursor desativado).
* **`agente_interativo.py`, `conversar_texto.py` e `tracker_portatil.py`**: Scripts auxiliares e variantes de apoio para testes, interação textual ou depuração em diferentes ambientes.

---

## 3. Procedimento de Instalação Passo a Passo

### Etapa 1: Atualização do Sistema e Pacotes Base

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y python3-venv python3-pip python3-opencv v4l-utils alsa-utils curl wget git
```

### Etapa 2: Criação do Ambiente Virtual e Bibliotecas Python

```bash
python3 -m venv ~/agente-env
source ~/agente-env/bin/activate
pip install --upgrade pip
pip install numpy requests websockets faster-whisper
```

### Etapa 3: Instalação do Ollama e do Modelo `llama3.2:3b`

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
ollama list
```

### Etapa 4: Instalação do Piper TTS e Modelo de Voz

```bash
source ~/agente-env/bin/activate
pip install piper-tts

mkdir -p ~/piper-voices
cd ~/piper-voices
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx.json
```

### Etapa 5: Obtenção do Repositório e Verificação de Dispositivos

```bash
git clone https://github.com/wilsoncanetekamacupa/agente_de_voz_e_seguimento_visual_tempo_real_pi5.git ~/agente-olhos
cd ~/agente-olhos
```

Verificar os dispositivos de vídeo e áudio reconhecidos pelo sistema:

```bash
v4l2-ctl --list-devices
arecord -l
aplay -l
```

---

## 4. Execução em Produção / Ambiente de Teste

O sistema requer quatro processos em execução simultânea (em terminais separados ou sessões `tmux`/`screen`). Em cada sessão, iniciar com:

```bash
source ~/agente-env/bin/activate
cd ~/agente-olhos
```

1. **Servidor WebSocket (`porta 8765`):**
   ```bash
   python3 servidor_olhos.py
   ```

2. **Servidor HTTP da interface visual (`porta 8080`):**
   ```bash
   python3 -m http.server 8080
   ```
   Aceder no navegador a `http://localhost:8080` ou `http://<IP-DO-RASPBERRY-PI>:8080`.

3. **Rastreador de movimento pela câmara:**
   ```bash
   python3 tracker_usb.py
   ```

4. **Agente de voz:**
   ```bash
   python3 agente_voz.py
   ```

---

## 5. Plano de Testes e Validação

### 5.1 Ligação WebSocket e Interface Visual
* Verificar se a porta `8765` está ativa:
  ```bash
  ss -tlnp | grep 8765
  ```
* Confirmar no navegador que o indicador apresenta o estado `WS: ligado`.
* Validar atalhos locais: teclas `1` (`espera`), `2` (`ouvindo`), `3` (`pensando`), `4` (`falando`), e tecla `Espaço` ou clique do rato para piscar.

### 5.2 Seguimento de Movimento pela Câmara
* Com `servidor_olhos.py`, `index.html` e `tracker_usb.py` ativos, movimentar-se à frente da câmara (`/dev/video8`).
* Confirmar que os olhos acompanham o movimento e que mover o cursor do rato não altera o direcionamento do olhar.

### 5.3 Captura e Reprodução de Áudio (ALSA)
```bash
arecord -D plughw:2,0 -f S16_LE -r 16000 -c 1 -d 3 /tmp/teste_mic.wav
aplay -D plughw:1,0 /tmp/teste_mic.wav
```

### 5.4 Síntese de Voz (Piper TTS)
```bash
source ~/agente-env/bin/activate
echo "Teste de síntese de voz no Raspberry Pi 5." | piper --model ~/piper-voices/pt_BR-faber-medium.onnx --output_file /tmp/teste_piper.wav
aplay -D plughw:1,0 /tmp/teste_piper.wav
```

### 5.5 Ciclo Conversacional Completo (`agente_voz.py`)
* Emitir uma frase curta e clara junto ao microfone.
* Observar a atualização visual dos estados (`ouvindo` -> `pensando` -> `falando` -> `espera`) e verificar a coerência e concisão da resposta reproduzida.

---

## 6. Controlo de Versões e Manutenção

### Enviar alterações locais para o GitHub
```bash
cd ~/agente-olhos
git add .
git commit -m "Atualização da documentação e código do projeto"
git push origin main
```

### Atualizar o repositório local a partir do GitHub
```bash
cd ~/agente-olhos
git pull origin main
```

---

## 7. Parâmetros e Considerações de Investigação

* **Latência e carga computacional:** A resolução `320x240` no `tracker_usb.py`, a precisão `int8` no modelo `tiny` do `faster-whisper`, o `keep_alive: 30m` no Ollama e o uso direto de `arecord`/`wave`/`numpy` foram adotados para manter a fluidez no Raspberry Pi 5.
* **Ajuste experimental:** Variáveis como `WHISPER_MODEL`, `temperature`, `num_predict`, `ALPHA`, `LIMIAR_PIXEIS` e `AREA_MINIMA` podem ser ajustadas para estudos comparativos de precisão, tempo de resposta e consumo de recursos.
=======
# Agente Olhos (v2.0)

Assistente local interativo com **olhos expressivos em 60 FPS**, **rastreamento visual híbrido** (rosto + movimento) e **pipeline completo de voz** (Whisper + Ollama + Piper) concebido para **Raspberry Pi 5** e desktop.

---

## Arquitetura

```text
  [ Câmara USB / Portátil ] ──► VisualTracker (Face + Movimento + Filtro One-Euro)
                                        │
                                        ▼
  [ Microfone ALSA ] ──► VAD Adaptativo + Pre-roll ──► Faster-Whisper
                                                            │
                                                            ▼
  [ Navegador / Ecrã ] ◄── HTTP + WebSocket (:8765) ◄── Ollama (/api/chat stream)
         │                     (EyesHub)                    │
         └──────────────► Chat direto & Controlo ───────────▼
                                                       Piper TTS ──► Coluna ALSA
```

### Principais Módulos

| Ficheiro / Pasta | Função |
| --- | --- |
| `run.py` | Launcher unificado (Servidor + UI + Visão + Voz num único comando) |
| `servidor_olhos.py` | Servidor HTTP + WebSocket RFC 6455 na mesma porta (`8765`, sem dependências externas) |
| `index.html` | Interface visual Canvas 60 FPS com 3 temas (`Minion`, `Cyber`, `OLED Bot`), painel de controlo e chat integrado |
| `tracker_usb.py` | Rastreador visual resiliente para câmara USB (descoberta V4L2 por ID/nome, modo híbrido) |
| `tracker_portatil.py` | Rastreador para portátil com janela de diagnóstico opcional (`--headless`) e reconexão |
| `agente_voz.py` | Pipeline de voz completo (VAD adaptativo, normalização de áudio, Whisper `base` beam=3, streaming LLM e Piper) |
| `conversar_texto.py` | Cliente de conversação via terminal com histórico persistente e comandos (`/limpar`, `/tema`) |
| `agente_interativo.py` | Inicia o servidor no tema `cyber` e abre automaticamente o navegador |
| `agente_olhos/` | Pacote modular (`config.py`, `memory.py`, `protocol.py`, `ws_transport.py`, `hub.py`, `vision.py`, `llm.py`, `voice.py`) |

---

## Modo Assistente Pessoal e Aprendizagem

O assistente guarda localmente em `data/memoria.json` (em voz, texto ou chat web) o seu perfil, factos, tarefas e correções de pronúncia:

- **Apresentar-se:** *"O meu nome é Wilson"*
- **Ensinar factos:** *"Lembra-te que eu trabalho com Raspberry Pi 5"* (também aprende automaticamente preferências duradouras durante a conversa)
- **Corrigir reconhecimento de voz:** *"Quando eu disser cama cupa quero dizer Kamacupa"* (melhora o `initial_prompt` do Whisper e a transcrição futura)
- **Tarefas e Lembretes:** *"Lembra-me de comprar café"*, *"Quais são as minhas tarefas?"*, *"Concluir tarefa café"*
- **Data e Hora exatas:** *"Que horas são?"*, *"Que dia é hoje?"*
- **Consultar / Limpar Memória:** *"O que sabes sobre mim?"*, *"Limpar conversa"*, *"Limpar toda a memória"*

---

## Instalação Rápida

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Nota:** No Raspberry Pi OS / Debian, o servidor `servidor_olhos.py` e `conversar_texto.py` funcionam apenas com a biblioteca padrão do Python 3.11+ e `requests`. Para visão (`opencv`) e voz (`faster-whisper` + `piper` + `alsa-utils`), instale as dependências no ambiente virtual ou via `apt`.

### Configuração Opcional

Copie `config.example.toml` para `config.toml` e ajuste os seus dispositivos e preferências:

```bash
cp config.example.toml config.toml
```

Também pode sobrepor qualquer parâmetro com variáveis de ambiente (`AGENTE_PORT`, `AGENTE_WS_URL`, `AGENTE_OLLAMA_MODEL`, `AGENTE_MIC_DEVICE`, `AGENTE_PLAYBACK_DEVICE`, `AGENTE_UI_THEME`, etc.).

---

## Execução

### 1. Launcher Unificado (Recomendado)

```bash
# Apenas servidor + interface web (abre http://localhost:8765)
python3 run.py --open

# Tudo junto no Raspberry Pi 5 (Servidor + Visão USB + Agente de Voz)
python3 run.py --vision --voice

# Modo Cyber com preview da câmara
python3 run.py --theme cyber --vision --preview --open
```

### 2. Execução Modular (Terminais Separados)

```bash
# Terminal 1: Hub HTTP + WebSocket
python3 servidor_olhos.py

# Terminal 2: Rastreador visual USB
python3 tracker_usb.py --mode hybrid

# Terminal 3: Agente de voz OU conversa por texto
python3 agente_voz.py
python3 conversar_texto.py
```

Depois abra `http://localhost:8765` (ou `http://<IP-DO-RASPBERRY>:8765`) no navegador.

---

## Controlos da Interface Web

- **Rato / Toque:** Clique para piscar; mova o cursor para testar o seguimento ocular (quando nenhuma câmara estiver ativa).
- **Atalhos de Teclado:**
  - `1`..`8`: Alternar estados (`espera`, `ouvindo`, `pensando`, `falando`, `feliz`, `surpreso`, `erro`, `dormindo`)
  - `Espaço`: Piscar
  - `T`: Alternar tema (`Minion` → `Cyber` → `OLED Bot`)
  - `M`: Ligar/desligar seguimento pelo rato
  - `H`: Abrir/fechar painel lateral de controlo e chat
  - `F`: Modo ecrã inteiro (Kiosk)

---

## Protocolo WebSocket e HTTP

- **WebSocket (`ws://<host>:8765`)**:
  - Ao ligar, o servidor envia imediatamente `{"type": "snapshot", ...}` com o estado atual.
  - Mensagens aceites:
    - Olhar: `{"type": "look", "x": -0.35, "y": 0.12, "origem": "usb:face"}`
    - Estado/Fala: `{"type": "state", "estado": "falando", "fala": "Olá!", "piscar": true}`
    - Nível de áudio: `{"type": "audio", "nivel": 0.72}`
    - Tema: `{"type": "theme", "tema": "cyber"}`
    - Chat direto: `{"type": "chat", "pergunta": "Que horas são?"}`
- **Endpoints HTTP (`http://<host>:8765`)**:
  - `GET /` — Interface web dos olhos
  - `GET /health` — Estado de saúde do servidor e clientes ativos
  - `GET /api/state` — Snapshot JSON atual
  - `POST /api/state` — Atualiza estado/tema/coordenadas via HTTP
  - `POST /api/chat` — Envia pergunta JSON `{"pergunta": "..."}` ao Ollama

---

## Testes

```bash
python3 -m unittest discover -s tests -v
```
>>>>>>> 943a097 (new agente updates)
