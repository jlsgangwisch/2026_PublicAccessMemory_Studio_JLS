document.addEventListener("click", handleUserInteraction, { capture: true });
document.addEventListener("keydown", handleUserInteraction, { capture: true });


window.addEventListener("click", () => {
  const ctx = new AudioContext();
  const osc = ctx.createOscillator();
  osc.frequency.value = 220;
  osc.connect(ctx.destination);
  osc.start();
  console.log("AudioContext state:", ctx.state, "Sample rate:", ctx.sampleRate);
  setTimeout(() => osc.stop(), 500);
}, { once: true });