<!DOCTYPE html>
<html lang="pt">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agente - Olhos Animados</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }

    body {
      background: #070b14;
      height: 100vh;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      overflow: hidden;
      font-family: system-ui, -apple-system, sans-serif;
      color: #94a3b8;
      padding: 24px;
    }

    .palco {
      display: flex;
      gap: min(8vw, 90px);
      align-items: center;
      justify-content: center;
    }

    .olho {
      width: min(30vw, 300px);
      height: min(30vw, 300px);
      background: radial-gradient(circle at 35% 30%, #7dd3fc 0%, #2563eb 55%, #1e3a8a 100%);
      border-radius: 50%;
      position: relative;
      overflow: hidden;
      box-shadow: 0 0 60px rgba(37, 99, 235, 0.35), inset 0 0 25px rgba(0, 0, 0, 0.45);
      transition: transform 0.25s ease, height 0.14s ease, border-radius 0.14s ease, box-shadow 0.25s ease;
    }

    .olho.piscar {
      height: 14px;
      border-radius: 999px;
    }

    .pupila {
      width: 38%;
      height: 38%;
      background: #090d16;
      border-radius: 50%;
      position: absolute;
      top: 50%;
      left: 50%;
      transform: translate(-50%, -50%);
      transition: transform 0.12s ease-out;
    }

    .brilho-grande {
      width: 34%;
      height: 34%;
      background: rgba(255, 255, 255, 0.92);
      border-radius: 50%;
      position: absolute;
      top: 14%;
      left: 16%;
    }

    .brilho-pequeno {
      width: 16%;
      height: 16%;
      background: rgba(255, 255, 255, 0.75);
      border-radius: 50%;
      position: absolute;
      bottom: 18%;
      right: 18%;
    }

    /* Estados do agente */
    body.ouvindo .olho {
      box-shadow: 0 0 70px rgba(56, 189, 248, 0.65);
      transform: scale(1.04);
    }

    body.pensando .olho {
      height: min(19vw, 190px);
      border-radius: 45%;
    }

    body.falando .olho {
      animation: pulsarFala 0.35s infinite alternate ease-in-out;
    }

    @keyframes pulsarFala {
      from { transform: scale(1); }
      to   { transform: scale(1.06); }
    }

    .estado-label {
      margin-top: 36px;
      font-size: 1.1rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      opacity: 0.75;
    }

    #fala-texto {
      margin-top: 16px;
      max-width: 80vw;
      text-align: center;
      font-size: 1.25rem;
      line-height: 1.45;
      color: #e2e8f0;
      min-height: 1.8em;
    }
  </style>
</head>
<body class="espera">
  <div class="palco">
    <div class="olho" id="olho-esq">
      <div class="pupila" id="pupila-esq">
        <div class="brilho-grande"></div>
        <div class="brilho-pequeno"></div>
      </div>
    </div>
    <div class="olho" id="olho-dir">
      <div class="pupila" id="pupila-dir">
        <div class="brilho-grande"></div>
        <div class="brilho-pequeno"></div>
      </div>
    </div>
  </div>

  <div class="estado-label" id="estado-texto">Pronto</div>
  <div id="fala-texto"></div>

  <script>
    const olhos = document.querySelectorAll('.olho');
    const pupilas = document.querySelectorAll('.pupila');
    const label = document.getElementById('estado-texto');
    const falaEl = document.getElementById('fala-texto');

    const textosEstado = {
      espera: 'Pronto',
      ouvindo: 'A ouvir...',
      pensando: 'A pensar...',
      falando: 'A falar...'
    };

    function moverPupilas(xNorm, yNorm) {
      const maxDesloc = 34;
      const dx = Math.max(-1, Math.min(1, xNorm)) * maxDesloc;
      const dy = Math.max(-1, Math.min(1, yNorm)) * maxDesloc;
      pupilas.forEach(p => {
        p.style.transform = `translate(calc(-50% + ${dx}px), calc(-50% + ${dy}px))`;
      });
    }

    function setEstado(estado) {
      document.body.className = estado;
      label.textContent = textosEstado[estado] || estado;
      if (estado === 'pensando') {
        moverPupilas(0.35, -0.55);
      } else if (estado === 'espera') {
        moverPupilas(0, 0);
      }
    }

    function piscar() {
      if (document.body.classList.contains('pensando')) return;
      olhos.forEach(o => o.classList.add('piscar'));
      setTimeout(() => {
        olhos.forEach(o => o.classList.remove('piscar'));
      }, 150);
    }

    (function agendarPiscar() {
      const atraso = 2500 + Math.random() * 3000;
      setTimeout(() => {
        piscar();
        agendarPiscar();
      }, atraso);
    })();

    setInterval(() => {
      if (document.body.classList.contains('espera')) {
        const rx = (Math.random() - 0.5) * 0.6;
        const ry = (Math.random() - 0.5) * 0.4;
        moverPupilas(rx, ry);
      }
    }, 2200);

    window.addEventListener('keydown', (e) => {
      if (e.key === '1') setEstado('espera');
      if (e.key === '2') setEstado('ouvindo');
      if (e.key === '3') setEstado('pensando');
      if (e.key === '4') setEstado('falando');
      if (e.key === ' ') { e.preventDefault(); piscar(); }
    });

    function conectarWS() {
      try {
        const hostWS = window.location.hostname || 'localhost';
        const ws = new WebSocket(`ws://${hostWS}:8765`);

        ws.onmessage = (event) => {
          const data = JSON.parse(event.data);
          if (data.estado) setEstado(data.estado);
          if (typeof data.x === 'number' && typeof data.y === 'number') {
            moverPupilas(data.x, data.y);
          }
          if (typeof data.fala === 'string') {
            falaEl.textContent = data.fala;
          }
          if (data.piscar) piscar();
        };

        ws.onclose = () => setTimeout(conectarWS, 2000);
        ws.onerror = () => ws.close();
      } catch (_) {
        setTimeout(conectarWS, 2000);
      }
    }

    conectarWS();
  </script>
</body>
</html>
