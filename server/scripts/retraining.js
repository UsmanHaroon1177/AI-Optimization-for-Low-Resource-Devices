#!/usr/bin/env node
// Retraining batches by hand (documentation/RETRAINING.md). In Docker: docker compose exec api node scripts/retraining.js status
//   status        how many reviewed, consented photos are waiting, and whether a batch is due
//   run           make a batch if one is due (what the API's daily check does)
//   run --force   make a batch now from whatever is waiting
const db = require('../src/models/db');
const retraining = require('../src/services/retraining');

async function main() {
  const [command = 'status', flag] = process.argv.slice(2);
  if (command === 'status') {
    const s = await retraining.getStatus();
    console.log(JSON.stringify(s, null, 2));
  } else if (command === 'run') {
    const batch = await retraining.runIfDue({ force: flag === '--force' });
    console.log(batch ? JSON.stringify(batch, null, 2) : 'No batch made: nothing is due (use --force to make one anyway).');
  } else {
    console.error('Usage: node scripts/retraining.js status | run [--force]');
    process.exitCode = 2;
  }
}

main()
  .catch((err) => {
    console.error(err);
    process.exitCode = 1;
  })
  .finally(() => db.pool.end());
