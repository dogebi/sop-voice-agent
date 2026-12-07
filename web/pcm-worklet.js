// Captures microphone audio at the context rate, averages it down to 16 kHz
// mono, and posts 100 ms Int16 frames to the page.
class PCMCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.targetRate = options.processorOptions?.targetRate ?? 16000;
    this.sourceRate = sampleRate; // global in AudioWorkletGlobalScope
    this.ratio = this.sourceRate / this.targetRate;
    this.frameSize = Math.round(this.targetRate * 0.1); // 100 ms
    this.acc = 0;
    this.count = 0;
    this.out = new Int16Array(this.frameSize);
    this.outIndex = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const channel = input[0];
    for (let i = 0; i < channel.length; i++) {
      this.acc += channel[i];
      this.count += 1;
      if (this.count >= this.ratio) {
        const sample = this.acc / this.count;
        this.acc = 0;
        this.count = 0;
        const clamped = Math.max(-1, Math.min(1, sample));
        this.out[this.outIndex++] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
        if (this.outIndex >= this.frameSize) {
          this.port.postMessage(this.out.slice(0).buffer);
          this.outIndex = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PCMCapture);
