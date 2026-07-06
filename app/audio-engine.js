const AudioEngine = (function () {
  let audioCtx = null;
  let masterGain = null;
  let heartbeatOsc = null;
  let heartbeatGain = null;
  let jitterInterval = null;
  let clickInterval = null;
  let isMuted = false;
  let telemetrySocket = null;
  let telemetrySocketUrl = null;
  let telemetrySocketHandlers = {};
  let reconnectTimer = null;
  let reconnectDelayMs = 1000;
  let reconnectEnabled = false;

  let visualizer = null;
  let visualizerRafId = null;
  let visualizerCanvas = null;
  let visualizerCtx = null;
  let waveformHistory = [];
  let currentFrequency = 100;
  let targetFrequency = 100;
  let currentState = 'healthy';
  let prefersReducedMotion = false;

  function emitTelemetryHook(name, payload) {
    const handler = telemetrySocketHandlers[name];
    if (typeof handler === 'function') {
      handler(payload);
    }
  }

  function clearReconnectTimer() {
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
  }

  function setConnectionStatus(status) {
    emitTelemetryHook('onStatus', status);
  }

  function normalizeTelemetryMessage(data) {
    const computeUtil = Number(data.computeUtil ?? data.gpu_util_pct ?? data.gpuUtil ?? 0);
    const memBandwidthPct = Number(data.memBandwidthPct ?? data.mem_util_pct ?? data.memoryPressure ?? 0);
    const powerW = Number(data.powerW ?? data.power_w ?? data.powerWatts ?? 0);
    return {
      ...data,
      computeUtil,
      memBandwidthPct,
      powerW,
      state: data.state || 'healthy',
      confidence: data.confidence,
      evidence: data.evidence
    };
  }

  function openTelemetrySocket() {
    if (!telemetrySocketUrl) return;

    clearReconnectTimer();

    if (telemetrySocket && telemetrySocket.readyState === WebSocket.OPEN) {
      telemetrySocket.close(1000, 'Reconnecting');
    }

    telemetrySocket = new WebSocket(telemetrySocketUrl);

    telemetrySocket.onopen = () => {
      reconnectDelayMs = 1000;
      setConnectionStatus({ status: 'connected', url: telemetrySocketUrl });
      emitTelemetryHook('onOpen', { url: telemetrySocketUrl });
      startHeartbeat();
    };

    telemetrySocket.onmessage = (event) => {
      let data = null;

      try {
        data = JSON.parse(event.data);
      } catch (error) {
        emitTelemetryHook('onError', error);
        return;
      }

      if (data.type === 'telemetry' || data.computeUtil !== undefined || data.gpu_util_pct !== undefined) {
        const telemetry = normalizeTelemetryMessage(data);
        if (!heartbeatOsc) {
          startHeartbeat();
        }
        updateHeartbeat(telemetry);
        emitTelemetryHook('onTelemetry', telemetry);
        return;
      }

      if (data.type === 'event' || data.event) {
        const eventName = data.event || data.type;
        switch (eventName) {
          case 'issue_detected':
            playIssueDetected();
            break;
          case 'processing':
            playProcessing();
            break;
          case 'success':
            playSuccess();
            break;
          case 'failed':
            playFailed();
            break;
          case 'human_intervention_required':
            playHumanInterventionRequired();
            break;
          default:
            break;
        }
        emitTelemetryHook('onEvent', data);
      }
    };

    telemetrySocket.onerror = (event) => {
      emitTelemetryHook('onError', event);
      setConnectionStatus({ status: 'error', url: telemetrySocketUrl });
    };

    telemetrySocket.onclose = (event) => {
      emitTelemetryHook('onClose', event);
      setConnectionStatus({ status: 'disconnected', url: telemetrySocketUrl, code: event.code, reason: event.reason });

      if (!reconnectEnabled) {
        return;
      }

      clearReconnectTimer();
      reconnectTimer = setTimeout(() => {
        reconnectDelayMs = Math.min(reconnectDelayMs * 1.6, 10000);
        openTelemetrySocket();
      }, reconnectDelayMs);
    };
  }

  function initAudio() {
    if (audioCtx) return;
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    masterGain = audioCtx.createGain();
    masterGain.gain.value = 0.8;
    masterGain.connect(audioCtx.destination);
    prefersReducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    initVisualizer();
  }

  function initVisualizer() {
    visualizerCanvas = document.getElementById('waveform-canvas');
    if (!visualizerCanvas) return;

    visualizerCtx = visualizerCanvas.getContext('2d');
    resizeVisualizer();
    window.addEventListener('resize', resizeVisualizer);
    startVisualizerLoop();
  }

  function resizeVisualizer() {
    if (!visualizerCanvas) return;
    const rect = visualizerCanvas.getBoundingClientRect();
    visualizerCanvas.width = rect.width * window.devicePixelRatio;
    visualizerCanvas.height = rect.height * window.devicePixelRatio;
    visualizerCtx.scale(window.devicePixelRatio, window.devicePixelRatio);
  }

  function getStateColor(state) {
    const colors = {
      'healthy': { r: 45, g: 212, b: 167 },
      'memory_bound': { r: 245, g: 166, b: 35 },
      'comms_bound': { r: 139, g: 127, b: 217 },
      'power_throttled': { r: 228, g: 65, b: 58 }
    };
    return colors[state] || colors['healthy'];
  }

  function startVisualizerLoop() {
    if (prefersReducedMotion) {
      drawFlatLine();
      return;
    }

    function loop() {
      drawWaveform();
      visualizerRafId = requestAnimationFrame(loop);
    }
    loop();
  }

  function drawFlatLine() {
    if (!visualizerCtx || !visualizerCanvas) return;
    const width = visualizerCanvas.width / window.devicePixelRatio;
    const height = visualizerCanvas.height / window.devicePixelRatio;
    visualizerCtx.fillStyle = '#060609';
    visualizerCtx.fillRect(0, 0, width, height);
    const color = getStateColor(currentState);
    visualizerCtx.strokeStyle = `rgba(${color.r}, ${color.g}, ${color.b}, 0.8)`;
    visualizerCtx.lineWidth = 2;
    visualizerCtx.shadowColor = `rgba(${color.r}, ${color.g}, ${color.b}, 0.6)`;
    visualizerCtx.shadowBlur = 8;
    visualizerCtx.beginPath();
    visualizerCtx.moveTo(0, height / 2);
    visualizerCtx.lineTo(width, height / 2);
    visualizerCtx.stroke();
  }

  function drawWaveform() {
    if (!visualizerCtx || !visualizerCanvas) return;

    const width = visualizerCanvas.width / window.devicePixelRatio;
    const height = visualizerCanvas.height / window.devicePixelRatio;
    const centerY = height / 2;

    currentFrequency += (targetFrequency - currentFrequency) * 0.08;

    const freqNorm = (currentFrequency - 100) / 250;
    const amplitude = height * 0.35 * (0.4 + freqNorm * 0.6);

    waveformHistory.push({
      freq: currentFrequency,
      time: Date.now(),
      amplitude: amplitude
    });

    const maxAge = 600;
    const now = Date.now();
    waveformHistory = waveformHistory.filter(p => now - p.time < maxAge);

    visualizerCtx.fillStyle = 'rgba(6, 6, 9, 0.15)';
    visualizerCtx.fillRect(0, 0, width, height);

    const color = getStateColor(currentState);

    visualizerCtx.strokeStyle = `rgba(${color.r}, ${color.g}, ${color.b}, 0.3)`;
    visualizerCtx.lineWidth = 6;
    visualizerCtx.shadowColor = `rgba(${color.r}, ${color.g}, ${color.b}, 0)`;
    visualizerCtx.shadowBlur = 0;
    drawTraceLine(width, height, centerY, true);

    visualizerCtx.strokeStyle = `rgba(${color.r}, ${color.g}, ${color.b}, 0.6)`;
    visualizerCtx.lineWidth = 2;
    visualizerCtx.shadowColor = `rgba(${color.r}, ${color.g}, ${color.b}, 0.8)`;
    visualizerCtx.shadowBlur = 12;
    drawTraceLine(width, height, centerY, false);

    visualizerCtx.strokeStyle = `rgba(${color.r}, ${color.g}, ${color.b}, 1)`;
    visualizerCtx.lineWidth = 1;
    visualizerCtx.shadowColor = `rgba(${color.r}, ${color.g}, ${color.b}, 0.4)`;
    visualizerCtx.shadowBlur = 4;
    drawTraceLine(width, height, centerY, false);
  }

  function drawTraceLine(width, height, centerY, isGlow) {
    if (waveformHistory.length < 2) return;

    const sliceWidth = width / 300;
    const now = Date.now();

    visualizerCtx.beginPath();

    for (let i = 0; i < waveformHistory.length; i++) {
      const point = waveformHistory[i];
      const x = (i) * sliceWidth;
      const age = (now - point.time) / 600;
      const fadeOut = 1 - age;
      const amplitude = point.amplitude * fadeOut;
      const phase = (point.freq / 100) * Math.PI * 2;
      const y = centerY + Math.sin(phase + i * 0.15) * amplitude;

      if (i === 0) {
        visualizerCtx.moveTo(x, y);
      } else {
        visualizerCtx.lineTo(x, y);
      }
    }

    visualizerCtx.stroke();
  }

  function setMasterVolume(vol) {
    if (!masterGain) return;
    masterGain.gain.setTargetAtTime(vol, audioCtx.currentTime, 0.02);
  }

  function muteAll() {
    if (!masterGain) return;
    isMuted = true;
    masterGain.gain.setTargetAtTime(0, audioCtx.currentTime, 0.02);
  }

  function unmuteAll() {
    if (!masterGain) return;
    isMuted = false;
    masterGain.gain.setTargetAtTime(0.8, audioCtx.currentTime, 0.02);
  }

  function startHeartbeat() {
    if (!audioCtx || heartbeatOsc) return;
    heartbeatOsc = audioCtx.createOscillator();
    heartbeatGain = audioCtx.createGain();
    heartbeatOsc.type = 'sine';
    heartbeatOsc.frequency.value = 100;
    heartbeatGain.gain.value = 0.08;
    heartbeatOsc.connect(heartbeatGain);
    heartbeatGain.connect(masterGain);
    heartbeatOsc.start();
    currentFrequency = 100;
    targetFrequency = 100;
  }

  function stopHeartbeat() {
    if (heartbeatOsc) {
      heartbeatOsc.stop();
      heartbeatOsc.disconnect();
      heartbeatOsc = null;
    }
    if (heartbeatGain) {
      heartbeatGain.disconnect();
      heartbeatGain = null;
    }
    if (jitterInterval) {
      clearInterval(jitterInterval);
      jitterInterval = null;
    }
    if (clickInterval) {
      clearInterval(clickInterval);
      clickInterval = null;
    }
    waveformHistory = [];
  }

  function updateHeartbeat(telemetry) {
    if (!heartbeatOsc || !audioCtx) return;
    const { memBandwidthPct, state } = telemetry;
    targetFrequency = 100 + (memBandwidthPct / 100 * 150);
    currentState = state || 'healthy';

    if (memBandwidthPct > 80 && state === 'comms_bound') {
      heartbeatOsc.frequency.setTargetAtTime(targetFrequency, audioCtx.currentTime, 0.05);
      if (!clickInterval) {
        clickInterval = setInterval(() => {
          if (!audioCtx || isMuted) return;
          const clickOsc = audioCtx.createOscillator();
          const clickGain = audioCtx.createGain();
          clickOsc.type = 'square';
          clickOsc.frequency.value = 80;
          clickGain.gain.setValueAtTime(0.06, audioCtx.currentTime);
          clickGain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.02);
          clickOsc.connect(clickGain);
          clickGain.connect(masterGain);
          clickOsc.start();
          clickOsc.stop(audioCtx.currentTime + 0.02);
        }, 150 + Math.random() * 100);
      }
    } else if (memBandwidthPct > 80) {
      heartbeatOsc.frequency.setTargetAtTime(targetFrequency, audioCtx.currentTime, 0.05);
      if (!jitterInterval) {
        jitterInterval = setInterval(() => {
          if (!heartbeatOsc || !audioCtx) return;
          const severity = (memBandwidthPct - 80) / 20;
          const jitter = (Math.random() - 0.5) * 40 * severity;
          heartbeatOsc.frequency.setTargetAtTime(targetFrequency + jitter, audioCtx.currentTime, 0.01);
        }, 50);
      }
    } else {
      if (jitterInterval) {
        clearInterval(jitterInterval);
        jitterInterval = null;
      }
      if (clickInterval) {
        clearInterval(clickInterval);
        clickInterval = null;
      }
      heartbeatOsc.frequency.setTargetAtTime(targetFrequency, audioCtx.currentTime, 0.05);
    }
  }

  function createOneShotOsc(type, freq, startTime, duration, attack, peakGain, decayTime) {
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = type;
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0, startTime);
    gain.gain.linearRampToValueAtTime(peakGain, startTime + attack);
    gain.gain.setTargetAtTime(0.001, startTime + attack, decayTime);
    osc.connect(gain);
    gain.connect(masterGain);
    osc.start(startTime);
    osc.stop(startTime + duration);
    osc.onended = () => {
      osc.disconnect();
      gain.disconnect();
    };
  }

  function playIssueDetected() {
    if (!audioCtx) return;
    const t = audioCtx.currentTime;
    createOneShotOsc('sine', 440, t, 0.25, 0.01, 0.15, 0.05);
    createOneShotOsc('sine', 550, t + 0.4, 0.25, 0.01, 0.15, 0.05);
    createOneShotOsc('sine', 550, t + 0.7, 3.5, 0.01, 0.15, 1.2);
  }

  function playProcessing() {
    if (!audioCtx) return;
    const t = audioCtx.currentTime;
    const pulses = 7;
    const toneDur = 0.12;
    const gapDur = 0.15;
    const startFreq = 250;
    const endFreq = 350;

    for (let i = 0; i < pulses; i++) {
      const freq = startFreq + (endFreq - startFreq) * (i / (pulses - 1));
      const start = t + i * (toneDur + gapDur);
      createOneShotOsc('triangle', freq, start, toneDur, 0.005, 0.12, 0.03);
    }
  }

  function playSuccess() {
    if (!audioCtx) return;
    const t = audioCtx.currentTime;
    const notes = [523, 659, 784, 1046];
    const noteLen = 0.2;
    const gap = 0.03;

    notes.forEach((freq, i) => {
      createOneShotOsc('sine', freq, t + i * (noteLen + gap), noteLen, 0.005, 0.18, 0.03);
    });

    createOneShotOsc('sine', 784, t + 4 * (noteLen + gap), 2.5, 0.01, 0.14, 0.8);
    createOneShotOsc('sine', 1046, t + 4 * (noteLen + gap), 2.5, 0.01, 0.14, 0.8);
  }

  function playFailed() {
    if (!audioCtx) return;
    const t = audioCtx.currentTime;

    const osc1 = audioCtx.createOscillator();
    const osc2 = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc1.type = 'square';
    osc2.type = 'square';
    osc1.frequency.value = 65;
    osc2.frequency.value = 70;
    gain.gain.setValueAtTime(0.2, t);
    gain.gain.setTargetAtTime(0.001, t + 1.2, 0.2);
    osc1.connect(gain);
    osc2.connect(gain);
    gain.connect(masterGain);
    osc1.start(t);
    osc2.start(t);
    osc1.stop(t + 1.5);
    osc2.stop(t + 1.5);
    osc1.onended = () => { osc1.disconnect(); gain.disconnect(); };
    osc2.onended = () => { osc2.disconnect(); };

    createOneShotOsc('square', 60, t + 1.3, 0.25, 0.005, 0.16, 0.08);
    createOneShotOsc('square', 60, t + 1.7, 0.25, 0.005, 0.16, 0.08);
  }

  function playHumanInterventionRequired() {
    if (!audioCtx) return;
    const t = audioCtx.currentTime;

    createOneShotOsc('sine', 784, t, 0.4, 0.01, 0.16, 0.1);
    createOneShotOsc('sine', 659, t + 0.8, 0.4, 0.01, 0.16, 0.1);
    createOneShotOsc('sine', 523, t + 1.6, 0.4, 0.01, 0.16, 0.1);

    createOneShotOsc('sine', 880, t + 2.4, 0.1, 0.005, 0.14, 0.02);
    createOneShotOsc('sine', 880, t + 2.7, 0.1, 0.005, 0.14, 0.02);

    createOneShotOsc('sine', 880, t + 3.4, 0.1, 0.005, 0.14, 0.02);
    createOneShotOsc('sine', 880, t + 3.7, 0.1, 0.005, 0.14, 0.02);
  }

  function connectTelemetry(wsUrl, handlers = {}) {
    telemetrySocketHandlers = handlers || {};
    telemetrySocketUrl = wsUrl;
    reconnectEnabled = true;
    openTelemetrySocket();
  }

  function disconnectTelemetry() {
    reconnectEnabled = false;
    clearReconnectTimer();
    if (telemetrySocket) {
      telemetrySocket.close(1000, 'Client disconnect');
      telemetrySocket = null;
    }
    setConnectionStatus({ status: 'disconnected', url: telemetrySocketUrl });
    if (visualizerRafId) {
      cancelAnimationFrame(visualizerRafId);
      visualizerRafId = null;
    }
  }

  return {
    initAudio,
    setMasterVolume,
    muteAll,
    unmuteAll,
    startHeartbeat,
    stopHeartbeat,
    updateHeartbeat,
    playIssueDetected,
    playProcessing,
    playSuccess,
    playFailed,
    playHumanInterventionRequired,
    connectTelemetry,
    disconnectTelemetry
  };
})();