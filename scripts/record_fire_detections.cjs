// Runs the web app's own wildfire model and box drawing, in a headless browser, on every frame
// of the computer-made demo clip. Writes the drawn frames and what the model found.
//
//   npm install --no-save playwright-core
//   BROWSER=/path/to/chrome-or-brave node scripts/record_fire_detections.cjs OUT_DIR
//
// The model is web/models/wildfire-640.onnx at the confidence set in web/models/manifest.json.
// The page loads ONNX Runtime from its CDN, as the live site does, so this needs a connection.
const { chromium } = require('playwright-core');
const fs = require('fs');
const http = require('http');
const path = require('path');

const repo = path.join(__dirname, '..');
const out = process.argv[2];
if (!out) throw new Error('give an output folder');
fs.mkdirSync(out, { recursive: true });

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.json': 'application/json', '.css': 'text/css', '.png': 'image/png', '.mp4': 'video/mp4' };
const CLIP = 'demo/assets/wildfire_demo.mp4';
const server = http.createServer((q, s) => {
  const url = q.url.split('?')[0];
  let file = url === '/clip.mp4' ? path.join(repo, CLIP) : path.join(repo, 'web', url);
  if (url.endsWith('/')) file = path.join(file, 'index.html');
  fs.readFile(file, (err, body) => {
    if (err) { s.writeHead(404).end(); return; }
    s.writeHead(200, { 'content-type': TYPES[path.extname(file)] || 'application/octet-stream' });
    s.end(body);
  });
});

server.listen(0, '127.0.0.1', async () => {
  const browser = await chromium.launch({ executablePath: process.env.BROWSER, headless: true });
  const page = await browser.newPage({ serviceWorkers: 'block' });
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.exposeFunction('saveFrame', (i, url) => fs.writeFileSync(
    path.join(out, `${String(i).padStart(4, '0')}.jpg`), Buffer.from(url.split(',')[1], 'base64')));
  const result = await page.evaluate(async () => {
    const { detect } = await import('./js/detect.js');
    const { drawDetections } = await import('./js/render.js');
    const manifest = await (await fetch('models/manifest.json')).json();
    const spec = manifest.wildfire;
    const video = document.createElement('video');
    video.muted = true;
    video.src = URL.createObjectURL(await (await fetch('clip.mp4')).blob());
    await new Promise((r) => { video.onloadeddata = r; });
    const fps = 25; // the clip's frame rate, see demo/make_demo_clip.py
    const count = Math.round(video.duration * fps);
    const canvas = document.createElement('canvas');
    const frames = [];
    for (let i = 0; i < count; i += 1) {
      await new Promise((r) => { video.onseeked = r; video.currentTime = (i + 0.5) / fps; });
      const image = await createImageBitmap(video);
      const found = await detect('wildfire', spec, `models/${spec.file}`, image);
      drawDetections(canvas, image, found);
      await window.saveFrame(i, canvas.toDataURL('image/jpeg', 0.92));
      frames.push(found.map((d) => ({ label: d.label, confidence: +d.confidence.toFixed(3), box: d.box.map(Math.round) })));
    }
    return { model: spec.file, threshold: spec.confThreshold, fps, clip: 'demo/assets/wildfire_demo.mp4', frames };
  });
  fs.writeFileSync(path.join(out, 'detections.json'), JSON.stringify(result));
  await browser.close();
  server.close();
});
