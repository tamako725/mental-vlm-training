# Security and data handling

- Never commit API keys, access tokens, cookies, `.env` files, SSH keys, or service credentials.
- Never commit raw/downloaded videos, generated private datasets, model weights, adapters, or checkpoints.
- Keep real media and annotations in ignored local directories or an access-controlled dataset store.
- Use environment variables or the server secret manager for credentials.
- Inspect staged files and run the repository secret scan before every push.
