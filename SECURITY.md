# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 2.x.x   | ✅ Active  |
| 1.x.x   | ❌ EOL     |

## Reporting a Vulnerability

**Please do NOT open a public GitHub issue for security vulnerabilities.**

To report a security issue, please email: **security@nlp-benchmark.ai**

Include:
- Type of issue (e.g., XSS, SQL injection, SSRF, arbitrary code execution)
- Path to the affected source file
- Any special configuration required to reproduce
- Step-by-step reproduction instructions
- Proof-of-concept or exploit code (if possible)
- Impact assessment

You will receive a response within **48 hours**. We aim to patch critical vulnerabilities within **7 days**.

## Security Best Practices

When deploying this platform:

1. **Never commit `.env` files** — use environment variables or a secrets manager
2. **Rotate API keys regularly** (Anthropic, W&B, etc.)
3. **Use HTTPS** in production (configure Nginx with Let's Encrypt)
4. **Limit upload size** — configured at 50MB by default in `configs/config.yaml`
5. **Run as non-root** — Docker containers already use `nlpuser` (UID 1000)
6. **Keep dependencies updated** — run `pip audit` or `safety check` regularly
