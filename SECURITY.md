# Security Policy

## Supported Versions

The project is pre-1.0; only the latest released minor version receives fixes.

| Version | Supported |
| ------- | --------- |
| 0.1.x   | ✅        |

## Reporting a Vulnerability

Please report suspected vulnerabilities privately using GitHub's
[private vulnerability reporting](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
on this repository, rather than opening a public issue.

Include:

- a description of the issue and its impact,
- steps to reproduce or a proof of concept,
- affected version(s).

You can expect an initial acknowledgement within a few days. Once a fix is
ready, a patch release will be cut and the advisory published.

## Scope

`audiolm-kit` runs entirely offline on NumPy and reads local WAV/`.npz` files.
The most relevant concerns are the file parsers (`audiolm.io.wav` and the `.npz`
loaders); reports about malformed inputs causing crashes or unexpected behavior
are welcome. Note that model archives are loaded with `allow_pickle=False`.
