const $ = id => document.getElementById(id);
let zh = navigator.language.startsWith('zh');
const t = (en, cn) => zh ? cn : en;
const states = ['clean','jitter','aligned'];
const fmt = x => x.toFixed(3);
const select = $('sample');
for (const [id, sample] of study.samples.entries()) {
  select.add(new Option(sample.name, id));
}
const cards = states.map(() => {
  const card = document.createElement('article');
  card.innerHTML = '<div class="panelhead"><span></span><span class="status"></span></div><img><div class="numbers"><span></span><b></b></div><div class="stat"><span></span><b></b></div><div class="stat"><span></span><b></b></div>';
  $('panels').append(card);
  return card;
});
function render() {
  const model = $('model').value;
  const factor = Number($('threshold').value) / 100;
  const threshold = study.models[model].low * factor;
  const sample = study.samples[Number(select.value)];
  const [x,y,a] = sample.motion;
  const good = sample.name.startsWith('good/');
  const kind = good ? t('Normal','正常品') : t('Defective','缺陷品');
  $('value').textContent = factor.toFixed(2) + '× · ' + fmt(threshold);
  $('motion').textContent = kind + '   /   ' + t('Shift ','平移 ') + x + ', ' + y + ' px   /   ' + t('Rotation ','旋转 ') + a + '°';
  const titles = [t('Original','原图'),t('Shift + rotation','模拟抖动'),t('After alignment','圆心对齐后')];
  const totals = cards.map((card,i) => {
    const frame = sample.images[i];
    const score = frame[model].score;
    const alarm = score > threshold;
    const status = card.querySelector('.status');
    card.querySelector('.panelhead span').textContent = titles[i];
    status.textContent = alarm ? (good?t('False alarm','误报'):t('Detected','检出')) : (good?t('Pass','通过'):t('Missed','漏检'));
    status.classList.toggle('error',alarm === good);
    const img = card.querySelector('img');
    const src = 'data:image/webp;base64,' + ($('heat').checked ? frame[model].overlay : frame.source);
    if (img.getAttribute('src') !== src) img.src = src;
    img.alt = titles[i] + ' · ' + sample.name;
    card.querySelector('.numbers span').textContent = t('Anomaly score','异常分数');
    card.querySelector('.numbers b').textContent = fmt(score);
    let fp=0, fn=0, normal=0;
    for (const row of study.samples) {
      const predicted = row.images[i][model].score > threshold;
      if (row.name.startsWith('good/')) {normal++; if(predicted) fp++;}
      else if (!predicted) fn++;
    }
    const lines=card.querySelectorAll('.stat');
    lines[0].firstElementChild.textContent=t('False alarms','全部正常图误报');
    lines[0].lastElementChild.textContent=fp+' / '+normal;
    lines[1].firstElementChild.textContent=t('Misses','全部缺陷图漏检');
    lines[1].lastElementChild.textContent=fn+' / '+(study.samples.length-normal);
    return {fp,fn};
  });
  const [before,after]=totals.slice(1);
  $('outcome').textContent = t('After alignment  ·  False alarms ','对齐前后  ·  误报 ') + before.fp + ' → ' + after.fp + t('   /   Misses ','   /   漏检 ') + before.fn + ' → ' + after.fn;
  $('all').textContent=t('All 83 original samples · 224 × 224','统计范围为全部 83 张样本 · 224 × 224');
}
function translate() {
  document.documentElement.lang = zh?'zh-CN':'en';
  $('language').textContent = zh?'English':'中文';
  $('title').textContent = t('What happens when a bottle shifts?','瓶口偏移后，模型还能判对吗？');
  $('intro').textContent = t('Replay recorded predictions. Change the threshold to see how many good bottles get flagged and how many defects slip through.','用实测预测重放同一张图。调整阈值，观察整批样本中误报和漏检如何变化。');
  $('modelLabel').textContent=t('Model','检测模型');
  $('caseLabel').textContent=t('Test sample','测试样例');
  $('thresholdLabel').textContent=t('Threshold','报警阈值');
  $('heatLabel').textContent=t('Heatmaps','叠加热力图');
  $('reset').textContent=t('Reset','恢复默认');
  $('method').textContent=t('How the experiment works','实验方法与适用范围');
  $('explain').textContent=t('Each original gets one paired shift of up to 15 pixels per axis and rotation of up to 10°. Alignment estimates the center of the outer contour and translates the image. Scores above the threshold trigger an alarm. The 1× threshold uses the 95th percentile of 42 normal calibration images. Images and scores are precomputed. This replay runs offline and does not process uploads.','每张原图固定一次随机变换，各轴平移最多 15 像素，旋转最多 10°。按外轮廓估计圆心并平移对齐。1 倍阈值取 42 张正常校准图分数的第 95 百分位，分数严格超过阈值时报警。图像和分数来自离线实验，上传检测请使用项目中的 Streamlit 应用。');
  $('credit').textContent=t('Resized images, simulated motion and model overlays','预览图经过缩放、模拟位移和模型叠加处理');
  render();
}
$('language').onclick=()=>{zh=!zh;translate();};
$('reset').onclick=()=>{$('threshold').value=100;$('model').value='patchcore';select.value=0;$('heat').checked=true;render();};
for(const id of ['threshold','sample','model','heat']) $(id).addEventListener('input',render);
translate();

