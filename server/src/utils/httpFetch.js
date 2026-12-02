// node-fetch v3 is ESM-only, so it is loaded lazily. Kept in its own module so tests can replace it: Jest cannot run
// the dynamic import without --experimental-vm-modules.
module.exports = (...args) => import('node-fetch').then(({ default: f }) => f(...args));
