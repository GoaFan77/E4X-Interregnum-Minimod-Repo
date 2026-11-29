# Agent Guidance

## What this repository contains

- Each top-level mod folder is a separate, optional minimod. Keep changes scoped to the folder for the minimod being changed; do not assume similarly named minimods share implementation or compatibility.
- `E4X ...` and `INT ...` names indicate the intended mod family, but they are not a complete compatibility guarantee. When both variants exist, use the matching one for the base mod. An E4X minimod without an INT-specific counterpart is generally usable with Interregnum unless its readme explicitly says otherwise. Check that minimod's `Readme.txt` (filename casing varies) before changing its behavior or documenting compatibility.
- A minimod is a layered override, not a complete copy of its base mod. Files absent from the minimod may be inherited from Enhanced 4X, Interregnum, Sins: Re, or the game. Do not add a duplicate just because a file is not present here.
- Keep work in this repository unless the request explicitly asks to change Enhanced 4X, Interregnum, or game reference files.

## Before editing

- Read the target minimod's readme and inspect all files in that minimod. The readme is the local source for player-facing purpose, dependencies, incompatibilities, and load order; do not infer those details from the folder name or another minimod's instructions.
- For inherited game definitions, compare the matching file in this repo, the working Enhanced 4X source, and the Rebellion reference files when available. Establish which layer owns the behavior before editing or copying a definition.
- Search references to affected entity IDs, resource names, and file paths. Check related definitions and assets so that renames or removals do not leave broken references.
- Preserve existing IDs, filenames, directory structure, and game data format. Follow nearby naming and formatting rather than making broad cleanup changes.

## Compatibility and load order

- An `INT` minimod may be incompatible with E4X even if its readme lists E4X among general compatibility notes; heed explicit warnings and exclusions.
- Do not assume minimods can all be combined. Check and update the target minimod's compatibility, required companion mods, and known conflicts when behavior changes.
- Keep load-order guidance specific to the minimod. Many minimods override their base mod and therefore load above it, but relative order among minimods varies; use the existing readme's stated order rather than inventing a universal sequence.
- The gameplay release may prescribe a shared relative order for its minimods beyond each readme's base-mod placement. Preserve that order in packaging and installation guidance when it is available; recheck it for each release.
- The Sins:Re compatibility add-ons require Sins:Remastered. For full E4X and Interregnum compatibility with Sins:Remastered, the current release instructions require both E4X Sins:Re and INT Sins:Re, loaded at the top of the stack. Reconfirm these requirements when updating release-specific guidance.
- When changing player-visible behavior, update that minimod's readme with the effect and any changed requirements, compatibility, conflicts, or load order. Avoid embedding version-specific release-page links as the source of truth.

## Files and validation

- Minimods mirror game content paths such as `GameInfo`, `Window`, `Mesh`, `Particle`, `Textures`, `Sound`, and related asset folders. Change only the relevant paths and preserve references between definitions and assets.
- Text game files are configured for CRLF checkout in `.gitattributes`; avoid manually normalizing line endings. Binary assets should remain binary.
- The repository-level `export-minimods.ps1` copies top-level mod folders, not root documentation. Keep repository guidance and tooling outside minimod folders unless it is intended to be shipped as part of a minimod.
- When preparing an updated minimod package, account for the release instruction to remove older minimod folders before extracting the new version; overwriting alone may leave files that were removed from the updated minimod.
- Validate the exact change: review the diff, check that referenced files exist and that compatibility/load-order documentation matches the target minimod. Use the game's converter or launch test when available; a text-only check does not establish in-game behavior.
- The minimods have different directory layouts, so do not treat a repository-wide conversion script as a validator without first checking its assumptions and the target files.
