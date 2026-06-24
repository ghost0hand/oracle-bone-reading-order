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
      script: 'npm.cmd',
      args: 'run dev',
      watch: false,
    },
  ],
};
