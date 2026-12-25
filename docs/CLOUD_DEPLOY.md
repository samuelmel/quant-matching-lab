# Deploy 24/7 na Nuvem (Paper-Live + Dashboard)

Este guia coloca o **Quant Matching Lab (Paper-Live 24/7)** no ar em menos de 5 minutos, usando um único container Docker (FastAPI + APScheduler + SQLite persistente + React/Tailwind Dashboard) — **sem chaves privadas de execução real** (apenas leitura pública da OKX).

---

## Opção 1 — Railway (Recomendado, 3 minutos)

1. Acesse [railway.app](https://railway.app) e faça login com sua conta do GitHub.
2. Clique em **New Project → Deploy from GitHub repo** e selecione `samuelmel/quant-matching-lab`.
3. O Railway detecta automaticamente o `Dockerfile` e o `railway.json` da raiz.
4. **Anexe um Volume Persistente (para o SQLite não zerar no redeploy):**
   - Na aba **Volumes** do serviço → **Add Volume** → Mount Path: `/app/data/cloud_runner`.
5. **Variáveis de ambiente (aba Variables):**
   - `PAPER_LIVE_DATA_DIR=/app/data/cloud_runner`
   - `ENABLE_CROSS_SECTIONAL=false` *(só mude para `true` se aprovar o OOS da Fase 1)*
6. Na aba **Settings → Networking → Generate Domain**, gere a URL HTTPS pública e abra no navegador/celular.

---

## Opção 2 — Render (Blueprint automático via `render.yaml`)

1. Acesse [dashboard.render.com](https://dashboard.render.com) → **New + → Blueprint**.
2. Conecte o repositório `samuelmel/quant-matching-lab`.
3. O Render lê automaticamente o `render.yaml` (Docker + healthcheck `/api/overview` + disco persistente em `/app/data/cloud_runner`).
4. Clique em **Apply** e aguarde o build (~2–3 min).

---

## Opção 3 — Rodar Localmente com Docker / Podman

```bash
docker compose -f docker-compose.cloud.yml up --build -d
# Acesse http://localhost:8000
```

## Agendamento Automático (UTC)
- **`00:02 UTC` (diário):** Executa a `v1` congelada (`spot_1d_long_only`, `trail=4.0`).
- **`00:05`, `08:05`, `16:05 UTC` (a cada 8h):** Atualiza o `Cash & Carry` Delta-Neutro (funding + basis).
- **A cada 15 min:** Atualiza preços da OKX, MTM, Drawdown e snapshots de Equity.
