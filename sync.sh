#!/usr/bin/env bash
# sync local repo -> vast.ai instance (tar over ssh; rsync not installed locally)
set -e
SSH="ssh -F /dev/null -p 36127 root@ssh6.vast.ai"
tar czf - --exclude='.git' --exclude='outputs' --exclude='runs' --exclude='__pycache__' -C "$(dirname "$0")" . \
  | $SSH 'mkdir -p /workspace/neo-tts && tar xzf - -C /workspace/neo-tts'
echo synced
