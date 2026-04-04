# AGENTS.md

This file records working conventions for the repository and is updated as the project evolves.

## Current scope

- We use `DepthCrafter` through `Replicate`, not local GPU inference.
- The first production path is one clip per run.
- Secrets live in `.env`.
- Priority: get a depth result that matches the working input clip in fps, duration, and resolution as closely as possible.
- A real Replicate run requires positive billing balance. An empty account returned `402 Insufficient credit`.

## Decisions

### 2026-04-05

- Implementation language: `Python`
- Interface: CLI script
- Preferred API input: `mp4`, not image sequence
- If the user works from Nuke, image sequence should first be rendered to a video intermediate
- Pinned Replicate model:
  - `chenxwh/depthcrafter:1c9bfc62fd0750ddadeccf1af4cdef4d74a8a064debd8152ade87f3c9dc30d2b`

## Known constraints

- Current Replicate version supports `process_length <= 280`
- `target_fps` is integer-only
- Clips longer than the limit will need explicit chunking/stitching logic

## Supported now

- One local video file or HTTPS URL as input
- Downloading `depth_video`
- Optional downloading of `npz`
- Optional conversion of `npz` into an `EXR` sequence with a float `Z` channel
- Post-processing `depth_video` through `ffmpeg` when available

## Likely next extensions

- Chunking and stitching for longer clips
- Exporting depth back to image sequence formats
- A dedicated preset for a Nuke pipeline

## Git rule from user

### 2026-04-05

- When the user says `sokhranis` / `sohranis` / `sohranis` (`сохранись`), create a commit of the current state
- Without explicit user approval, do not touch staged or unstaged git state and do not create commits
