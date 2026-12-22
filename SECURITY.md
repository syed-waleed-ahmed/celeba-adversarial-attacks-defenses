# Security Policy

## Supported versions

This is a finished course project. Only the latest commit on `main` is supported; earlier tagged releases get no fixes.

## Reporting a vulnerability

Please do not open a public issue for a security problem. Report it privately through GitHub's private
vulnerability reporting: open the repository's **Security** tab and choose **Report a vulnerability**. You can
expect an acknowledgement within a few business days.

## Scope

The code trains and attacks a local model. It runs no server and needs no credentials. The one sensitive step is
loading a checkpoint: `load_checkpoint` calls `torch.load` with `weights_only=True`, so a checkpoint can hold only
tensors and plain values and cannot run code when it is loaded. Even so, load checkpoints only from sources you
trust.
