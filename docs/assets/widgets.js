// Bespoke Interactive Labs for MLC Classic (Machine Learning Compilation)
(function () {
  const REGISTRY = {
    'mlc-schedule-sim'(el) {
      const STEPS = [
        { k: 'naive', n: '0. 朴素三层循环 (i, j, k)', ms: 1850, code: 'for i in 0..128:\n  for j in 0..128:\n    for k in 0..128:\n      C[i,j] += A[i,k] * B[k,j]', note: 'B 按列跨步访存导致大量 L1 Cache Miss，无寄存器/并行优化' },
        { k: 'split', n: '1. split + reorder 循环分块', ms: 420, code: 'j0, j1 = sch.split(j, factors=[None, 8])\nsch.reorder(i, j0, k, j1)', note: '将 j 拆出长度为 8 的内层块并移至 k 之内，B[k, j0*8 + j1] 连续命中缓存行' },
        { k: 'decomp', n: '2. decompose_reduction 初始化分离', ms: 340, code: 'block_init = sch.decompose_reduction(block_Y, k)', note: '把初始化 C=0 与规约累加拆分为独立 Block，释放后续向量化与并行空间' },
        { k: 'vec', n: '3. parallel + vectorize SIMD 加速', ms: 62, code: 'sch.parallel(i)\nsch.vectorize(j1)', note: '外层 i 多核线程并行 + 内层 j1=8 映射至 AVX2/NEON 256-bit SIMD 指令（~30× 提速）' }
      ];
      let cur = 'naive';
      function render() {
        const s = STEPS.find(x => x.k === cur) || STEPS[0];
        const speedup = (STEPS[0].ms / s.ms).toFixed(1);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互实验室 · TensorIR Schedule 等价变换与矩阵乘逐阶提速模拟器</div>
            <span class="w-badge">${s.ms} ms · ${speedup}× 加速</span>
          </div>
          <div class="w-btn-group" style="margin:0.5rem 0;">${STEPS.map(x => `<button type="button" class="w-btn ${x.k===cur?'active':''}" data-k="${x.k}">${x.n}</button>`).join('')}</div>
          <pre style="margin:0.5rem 0;padding:0.7rem 0.85rem;border-radius:8px;background:#0d1117;color:#e6edf3;font-size:0.8rem;overflow-x:auto;"><code>${s.code}</code></pre>
          <div style="font-size:0.84rem;color:var(--text-muted);">${s.note}</div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'mlc-gpu-bind'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · GPU TensorIR 线程绑定与 Shared Memory 分块访存复用</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>矩阵尺寸 N (N×N)</span><span class="w-val" data-vn>1024</span></span><input type="range" min="256" max="4096" step="256" value="1024" data-n /></label>
          <label class="w-field"><span class="w-field-row"><span>Block Tile L (L×L)</span><span class="w-val" data-vl>32</span></span><input type="range" min="8" max="64" step="8" value="32" data-l /></label>
          <label class="w-field"><span class="w-field-row"><span>VThread / 寄存器分块 V</span><span class="w-val" data-vv>4</span></span><input type="range" min="1" max="8" step="1" value="4" data-v /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const nEl = el.querySelector('[data-n]'), lEl = el.querySelector('[data-l]'), vEl = el.querySelector('[data-v]');
      const vn = el.querySelector('[data-vn]'), vl = el.querySelector('[data-vl]'), vv = el.querySelector('[data-vv]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const N = +nEl.value, L = +lEl.value, V = +vEl.value;
        vn.textContent = N; vl.textContent = `${L}×${L}`; vv.textContent = `${V}×${V}`;
        const grid = Math.ceil(N / L);
        const gmemReduction = L;
        const smemPerBlockKB = (2 * L * L * 4) / 1024;
        const regsPerThread = V * V + 2 * V;
        badge.textContent = `Grid (${grid}×${grid}) · GMEM 复用率 ${gmemReduction}×`;
        kpis.innerHTML = `
          <div class="w-kpi"><div class="w-kpi-label">总 CTA (Block) 数</div><div class="w-kpi-val">${(grid*grid).toLocaleString()}</div></div>
          <div class="w-kpi"><div class="w-kpi-label">每 Block Shared Mem</div><div class="w-kpi-val" style="color:var(--primary)">${smemPerBlockKB.toFixed(1)} KB</div></div>
          <div class="w-kpi"><div class="w-kpi-label">每线程累加+缓存寄存器</div><div class="w-kpi-val">~${regsPerThread} regs</div></div>
          <div class="w-kpi"><div class="w-kpi-label">SMEM → 寄存器复用</div><div class="w-kpi-val">${V}×</div></div>
        `;
      }
      [nEl, lEl, vEl].forEach(i => i.addEventListener('input', draw));
      draw();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
