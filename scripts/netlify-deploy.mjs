/**
 * Zip apps/web/dist and upload a production deploy to Netlify.
 */
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';
import { execSync } from 'node:child_process';

const SITE_ID = '49230fb2-2345-4d8f-b7de-a1bd328fd81e';
const DIST = path.resolve('apps/web/dist');
const ZIP = path.resolve('tmp-web-dist.zip');

function loadToken() {
  const configPath = path.join(
    process.env.APPDATA || path.join(os.homedir(), 'AppData', 'Roaming'),
    'netlify',
    'Config',
    'config.json',
  );
  const cfg = JSON.parse(fs.readFileSync(configPath, 'utf8'));
  const first = Object.values(cfg.users || {})[0];
  const token = first?.auth?.token;
  if (!token) throw new Error('No Netlify auth token. Run netlify login.');
  return token;
}

function zipDist() {
  if (fs.existsSync(ZIP)) fs.unlinkSync(ZIP);
  // PowerShell Compress-Archive
  execSync(
    `powershell -NoProfile -Command "Compress-Archive -Path '${DIST}\\*' -DestinationPath '${ZIP}' -Force"`,
    { stdio: 'inherit' },
  );
}

async function main() {
  if (!fs.existsSync(DIST)) throw new Error(`Missing ${DIST}`);
  const token = loadToken();

  const siteRes = await fetch(`https://api.netlify.com/api/v1/sites/${SITE_ID}`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!siteRes.ok) throw new Error(`getSite ${siteRes.status}: ${await siteRes.text()}`);
  const site = await siteRes.json();
  console.log('Site OK:', site.ssl_url || site.url);

  zipDist();
  const zipBuf = fs.readFileSync(ZIP);
  console.log('Zip size:', zipBuf.length);

  const deployRes = await fetch(
    `https://api.netlify.com/api/v1/sites/${SITE_ID}/deploys?title=bkblackjack-prod`,
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${token}`,
        'Content-Type': 'application/zip',
      },
      body: zipBuf,
    },
  );
  const text = await deployRes.text();
  if (!deployRes.ok) throw new Error(`deploy ${deployRes.status}: ${text}`);
  const deploy = JSON.parse(text);
  console.log('Deploy id:', deploy.id);
  console.log('State:', deploy.state);
  console.log('URL:', deploy.ssl_url || deploy.url);
  console.log('Deploy URL:', deploy.deploy_ssl_url || deploy.deploy_url);

  // Poll until ready
  for (let i = 0; i < 30; i++) {
    await new Promise((r) => setTimeout(r, 2000));
    const s = await fetch(`https://api.netlify.com/api/v1/deploys/${deploy.id}`, {
      headers: { Authorization: `Bearer ${token}` },
    });
    const d = await s.json();
    console.log('Poll:', d.state);
    if (d.state === 'ready' || d.state === 'current') {
      console.log('LIVE:', d.ssl_url || site.ssl_url);
      return;
    }
    if (d.state === 'error') throw new Error(`Deploy error: ${d.error_message}`);
  }
  throw new Error('Deploy timeout');
}

main().catch((e) => {
  console.error(e.message || e);
  process.exit(1);
});
