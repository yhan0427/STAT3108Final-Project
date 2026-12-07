# Deploy Portfolio Risk Lab and financial research reports

This runs the same workspace and Portfolio Lab as the local preview. It uses a
private data mount and a password-protected website behind an HTTPS reverse
proxy. Local development still starts on loopback without website credentials.

## 1. Prepare code and data

From the project root on the research machine:

```sh
.venv/bin/python scripts/stage_workspace_data.py /absolute/private/workspace-data
docker build -f deploy/Dockerfile -t portfolio-risk-lab:review .
```

The data directory is separate from the container image and Git. Transfer it
only to the intended private host using the operator's protected channel. It
includes the market input files needed for the existing replay, archived
predictions and the derived SEC earnings archives. It excludes local settings,
training weights, raw SEC responses and 2026 market outcomes. The deployment
should use an access scope compatible with the operator's data rights.

## 2. Start behind HTTPS

Set these variables in the host's secret manager, or export them from a private
shell on the host:

- `WORKSPACE_ORIGIN`: the exact HTTPS address, such as
  `https://research.example.org`, with no trailing slash.
- `WORKSPACE_PASSWORD`: a random password at least 24 characters long. Viewers
  sign in with the username `research`.
- Optional `OPENAI_API_KEY` and `OPENAI_MODEL`: the base charts, financial
  analysis and PDF export work without these. Configure the key to include the
  model's evidence-linked interpretation in the web report and PDF.

On a Linux host with a TLS reverse proxy, start the container as an unprivileged
operator who can read the staged directory:

```sh
docker run -d --name portfolio-risk-lab --restart unless-stopped \
  --user "$(id -u):$(id -g)" \
  --publish 127.0.0.1:8766:8766 \
  --mount type=bind,source=/absolute/private/workspace-data,target=/workspace-data,readonly \
  --env WORKSPACE_ORIGIN --env WORKSPACE_PASSWORD --env OPENAI_API_KEY --env OPENAI_MODEL \
  portfolio-risk-lab:review
```

Point the HTTPS root at `http://127.0.0.1:8766` on the same machine. Preserve
the original public `Host`, browser `Origin`, and `Authorization` headers.
Keep the unencrypted backend bound to loopback. The browser cannot change the
server's model credentials in hosted mode. Run a single instance while optional
agent interpretations are kept in process memory.

## 3. Verify the actual URL

Run the deployment check from a machine with `requests` and `pypdf` installed.
It prompts for the password unless `WORKSPACE_PASSWORD` is already set. It checks
the login challenge, disabled local model settings, portfolio replay, full ticker
roster, SEC PDF links, and full versus sparse report layouts. Add `--check-model`
to make one model request and compare the resulting commentary with the downloaded
PDF.

```sh
python deploy/verify.py https://research.example.org
```

Follow with a browser check:

1. Open the HTTPS URL without logging in and confirm it asks for credentials.
2. Sign in and open Portfolio Lab. Load the default portfolio and reveal one
   historical result.
3. Open Company Outlook, select AAPL, generate a report and download the PDF.
   Check the annual financial table, charts, and linked SEC filings.
4. Repeat with PSKY at the reference date to verify the missing annual history
   message and PDF. With a server-side model key, generate one report and check
   that the interpretation appears both in the browser and in the downloaded PDF.
