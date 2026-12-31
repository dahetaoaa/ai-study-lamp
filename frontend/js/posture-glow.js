// 坐姿光效：坐姿偏离时屏幕四周泛光，持续不正时弹窗。主应用与坐姿检测页共用。

/** 陪伴状态 → 光效级别：off 端正或未监测 | deviating 偏离 | persistent 持续不正。 */
export function postureGlowState(comp) {
  const on = Boolean(comp && comp.enabled !== false && comp.posture_active);
  return {
    level: on ? comp.posture_level || 'off' : 'off',
    label: on && comp.posture_status === 'alert' ? comp.posture_label || '' : '',
  };
}

/** 弹窗开合：关闭后，本次不正结束前不再弹出。 */
export function posturePopup(level, dismissed) {
  if (level !== 'persistent') return { open: false, dismissed: level === 'off' ? false : dismissed };
  return { open: !dismissed, dismissed };
}

export function createPostureGlow() {
  const glow = document.createElement('div');
  glow.className = 'pg';
  glow.dataset.level = 'off';
  glow.setAttribute('aria-hidden', 'true');

  const pop = document.createElement('div');
  pop.className = 'pg-pop';
  pop.setAttribute('role', 'alert');
  pop.hidden = true;
  const title = document.createElement('strong');
  const issues = document.createElement('span');
  const ok = document.createElement('button');
  ok.type = 'button';
  ok.className = 'pg-ok';
  ok.textContent = '知道了';
  title.textContent = '坐姿不正';
  pop.append(title, issues, ok);
  document.body.append(glow, pop);

  let level = 'off';
  let dismissed = false;

  function apply() {
    const next = posturePopup(level, dismissed);
    dismissed = next.dismissed;
    pop.hidden = !next.open;
  }
  ok.addEventListener('click', () => { dismissed = true; apply(); });

  return {
    update(state) {
      level = state.level;
      glow.dataset.level = level;
      if (issues.textContent !== state.label) issues.textContent = state.label;
      issues.hidden = !state.label;
      apply();
    },
  };
}
