import { spawnSync } from 'node:child_process';

const data = JSON.stringify({ site_id: '49230fb2-2345-4d8f-b7de-a1bd328fd81e' });
const result = spawnSync(
  'npx.cmd',
  ['--yes', 'netlify-cli', 'api', 'getSite', '--data', data],
  { encoding: 'utf8', windowsVerbatimArguments: true },
);
process.stdout.write(result.stdout || '');
process.stderr.write(result.stderr || '');
process.exit(result.status ?? 1);
