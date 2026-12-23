// Runs the unmodified script from docs/buffet-hopf-lab.html under Node, with a stub page,
// and prints JSON for test_lab.py.
//   node lab_engine.js tables              the EIG_DATA embedded in the page
//   node lab_engine.js states              one residual, multigrid cycle and steady state per grid
//   node lab_engine.js verdicts 0 5 13     full live runs for the given grid indices
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const html = fs.readFileSync(path.join(__dirname, "../docs/buffet-hopf-lab.html"), "utf8");
const script = html.slice(html.lastIndexOf("<script>") + 8, html.lastIndexOf("</script>"));

const element = () => ({
  style: {}, dataset: {}, classList: { toggle() {} }, offsetParent: null, // null skips drawing
  addEventListener() {}, setAttribute() {}, appendChild() {}
});
// Use the main context: a separate vm context makes every Math lookup slow (about 10x overall).
Object.assign(globalThis, {
  document: { getElementById: element, createElement: element, querySelectorAll: () => [] },
  window: { addEventListener() {} },
  requestAnimationFrame() {},
  args: process.argv.slice(3).map(Number)
});
vm.runInThisContext(script);

const commands = {
  tables: `EIG_DATA`,

  states: `EIG_DATA.grids.map(g => {
    const m = makeGrid(64, g.mode, g.ratio), mc = makeGrid(32, g.mode, g.ratio), n = m.n;
    const W = new Float64Array(3 * n);
    for (let i = 0; i < n; i++) {
      W[i] = 0.75 * Math.tanh((0.4 - m.xc[i]) / 0.05);
      W[n + i] = 0.3 * Math.sin(3 * m.xc[i]);
      W[2 * n + i] = 0.2 * Math.cos(5 * m.xc[i]);
    }
    const residual = new Float64Array(3 * n);
    computeResidual(W, 4.9, m, residual);
    const cycle = new Float64Array(W);
    fasMgCycle(cycle, 4.9, m, mc);

    sim.gridIdx = EIG_DATA.grids.indexOf(g);
    initSimulation();
    return { mode: g.mode, ratio: g.ratio, W: [...W], residual: [...residual], cycle: [...cycle], steady: [...sim.W_base] };
  })`,

  verdicts: `args.flatMap(idx => [3.6, 4.0, 4.4, 4.7, 5.0, 5.3, 5.8, 6.4].map(alpha => {
    sim.gridIdx = idx;
    sim.alpha = alpha;
    initSimulation();
    while (sim.tickCount < MAX_TICKS) advanceSim();
    return {
      grid: idx, alpha,
      singh: verdict(sim.histMG),
      decoupled: sim.impDiverged ? "DIVERGED" : verdict(sim.histIMP),
      coupled: sim.cplDiverged ? "DIVERGED" : verdict(sim.histCPL)
    };
  }))`
};
console.log(JSON.stringify(vm.runInThisContext(commands[process.argv[2]])));
