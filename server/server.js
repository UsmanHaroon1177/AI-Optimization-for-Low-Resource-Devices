const app = require('./src/app');
const config = require('./src/config');
const retraining = require('./src/services/retraining');

app.listen(config.port, () => {
  console.log(`SkinSense server running on port ${config.port}`);
  // Turns reviewed, consented photos into a retraining batch once RETRAIN_MIN_CORRECTIONS or RETRAIN_INTERVAL_DAYS
  // is reached (documentation/RETRAINING.md).
  retraining.startScheduler();
});
