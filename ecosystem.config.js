module.exports = {
  apps: [
    {
      name: 'backend',
      script: 'backend/main.py',
      interpreter: 'python',
      cwd: '.',
      watch: false,
      env: {
        PYTHONUNBUFFERED: '1',
      },
    },
    {
      name: 'frontend',
      cwd: './frontend',
      script: 'node_modules/vite/bin/vite.js',
      interpreter: 'node',
      watch: false,
    },
  ],
};
