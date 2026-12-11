# REasy Editor v0.7.7 ![GitHub all releases](https://img.shields.io/github/downloads/seifhassine/REasy/total)

<p align="center">
  <img src="resources/images/reasy_editor_logo.png" alt="REasy Editor Logo" style="max-width:300px;">
</p>


<br>

**REasy Editor** is a quality-of-life toolkit for RE games that currently supports viewing and editing of some RE Engine files. It also includes miscellaneous tools to speed up your work. 
Supports RSZ files (SCN, PFB, User) from all games, as well as UVAR, MSG, MOTBANK, MESH and CFIL files.

REasy GUI is currently available in English and Chinese.

For agent workflows, run `.\.venv\Scripts\python.exe -m tools --help` from the repository root.
The [resource CLI](docs/cli.md) provides typed JSON queries, verified edits, dry runs, and batch plans for FSM, motion/CLIP, PFB/RSZ, RCOL, EFX, and audio graphs.
For Rise MOTLIST 528, it supports structural CLIP sequence, node, property, and key copy/delete, including slot overrides and cross-file donors.

Resource version tags select known game/layout profiles directly. Unknown tags are probed against implemented readers with structural validation; ambiguous or incompatible data fails with the candidate errors. The declared tag is retained separately from the selected layout and preserved on save. This applies to RCOL, MOTLIST/LMT and embedded MOT/CLIP, MOTFSM transition records, EFX, GUIR, MESH, GCF/IFT/OFT, PRB/LPRB, WEL, UCLS and PAK entry tables. It does not add decoding or writing for layouts that are not implemented.

The FSM editor resolves node, condition, and transition-event references inline. All parsed array types use the same expandable property tree, including object references, structs, and nested arrays. Typed element edits and array add/duplicate/remove operations support undo/redo and verified native RSZ serialization.

## Scripts and reusable APIs

| Location | Responsibility |
| --- | --- |
| `tools/` | The [resource CLI](docs/cli.md) (`python -m tools`), including [FSM commands](docs/fsm_cli.md); only argument handling, loading, results and publication |
| `file_handlers/` | Format models, serialization and native edits: RSZ graph copies and scalar edits, FSM operations (`motfsm/operations`), PFB elements, RCOL requests, CLIP event edits, and JSON inspection views (`<format>/inspection.py`) |
| `file_handlers/motion/` | Shared MOTLIST models (`mot*`, `sequence`), `evaluation` and `runtime`; per-game dialects in `mhr/` (Rise codec and native authoring), `wilds/`, `lmt/` (XX and World LMT), shared bake helpers in `baking/`, and the Qt viewers in `preview/` |
| `services/mhr/` | Game recipes combining native operations: FSM branch plans and Action pointers, move bundles, and [motion batch builds](docs/mhr_motion_writer.md) |
| `services/audio/` | WEM conversion, Wwise toolchain, IR conversion, playback graph batch import and wwiser XML cross-checks; native RIFF metadata lives in `file_handlers/sound/` |
| `services/pak/`, `services/rsz/` | GUI tool backends: PAK/Fluffy export, file lists and tool downloads; RSZ value search, data matching, PFB references and outdated-file detection |
| `services/file_io.py` | Input protection and staged candidate publication shared by command-line and service callers |
| `scripts/` | Repository environment, translations, dump maintenance and `run_tests.py` |
| `scripts/data/` | Data generation: EFX schemas (`generate_efx_schema.py`), RSZ string lists, template field patches |
| `scripts/dev/` | Corpus audits (`audit_efx.py`), World/Rise motion comparison (`preview_mhw_pair.py`), SCN benchmark |
| `tests/test_*.py` | Automated regressions (`python scripts/run_tests.py [--fast]`); native corpus files remain local |
| `tests/fixtures/` | Explicit offline candidate generators and manual Lua checks; fixed sample identities are test data |

New reusable operations belong beside their native format. Game-specific selection
and composition belong in `services/mhr`; command modules handle arguments, loading,
results and publication. Keep mod paths, chosen resource IDs and deployment in the
consuming project.

`file_handlers.rsz.graph_copy.copy_graph` copies referenced instances with alias and
userdata remapping. `file_handlers.rsz.effect_elements.clone_element` and
`file_handlers.rcol.editing.clone_request_set` edit native models without a viewer.
The [FSM API guide](docs/fsm_cli.md#reusable-python-apis) distinguishes generic
graph primitives and operations from the MHR branch recipes.

Generated-resource regression tests run on Windows and Linux through
`.github/workflows/authoring-tests.yml`. Tests needing extracted game corpora remain
separate and skip explicitly when those local assets are absent.

External USER/PFB/SCN dependency maintenance lives in
`file_handlers.rsz.userdata_dependencies`: `dependencies(file)`, `synchronize(file)`
and `verify(file)`. Synchronization is explicit after external-reference edits;
it replaces the header list from RSZ references and preserves surviving row metadata.
It is not an automatic normalization pass for arbitrary files or embedded userdata.

`file_handlers.motfsm.map_ownership.detach_state_maps(raw, locations, registry=None)`
assigns fresh map IDs to `(node_index, state_index)` pairs, preserving transition
data records and validating the reopened result. `fsm state-own-map` uses this same
implementation and resolves the target's hash and extension together.

The LongSword validation chain is now `tests/fixtures/new_action_fixture.py` →
`node_condition_fixture.py` → `atk101_fixture.py`; retain its exact source hashes.
The accompanying `reasy_*_check.lua` files are manual runtime checks, not autorun
scripts. `tests/fixtures/native_graph_writer.py OUTPUT SOURCE...` exercises the
native graph writer on an explicit corpus. Monster-specific policies, rig mappings,
resource selection, build history and deployment belong in the consuming project.


<br>
<br>
<p align="center">
<img alt="image" src="https://github.com/user-attachments/assets/1ec4648a-a10d-4b5f-aed5-a654995a5d32"  width=70%/>
</p>

<br>


## Features

<br>
<div align="center">

<sub><sup>Note: Below formats are listed according to source code. The release archive may be outdated and might not yet support them.</sup></sub>  
<sub><sup>Note 2: Many formats are not supported in RE7 non-rt.</sup></sub>  
| File Type | Support | Tested On |
|-----------|---------|-----------|
| UVAR      | ✅       | Most Titles  |
| RCOL      | ✅ <sub><sup>[RE7 unsupported; Wilds .38 uses layout 27 and a matching RSZ registry]</sup></sub> | Most titles |
| SCN/PFB/User       | ✅       | Most titles       |
| LPRB/PRB       | ✅ <sub><sup>[Read-only probe data; SCN OBB transform editing]</sup></sub>      |  Most titles      |
| MSG       | ✅       | Most titles      |
| MESH (3D Viewing)       | ✅ <sub><sup>[RE7, KGPG NOT SUPPORTED]</sup></sub>       | Most titles      |
| PAK       | ✅       | Most titles      |
| CFIL       | ✅       | Most titles      |
| MOTBANK       | ✅       | Most titles      |
| MCAMBANK       | ✅       | Most titles      |
| TEX/DDS       | ✅ <sub><sup>[Viewing/Conversion]</sup></sub>      | Most titles      |
| MDF       | ✅       |    Most titles   |
| BNK/PCK       | ✅       |Main titles moddable, rest are read-only|
| WEL       | ✅       |    Most titles|
| WCC/WCP/WCST/WGS/WSS/WCSW/WCSS/WCSA/WCSF       | ✅       |    Most titles |
| UVS       | ✅       |    Most titles   |
| CLIP/TML/UCURVE       | ✅       |    Most titles (up to Pragmata)  |
| MOTLIST       | DMC5 Previewing Only       |    DMC5  |
| GUI       | ✅      |    DMC5  |
| CDEF       | Coming Soon       |       |
| EFX       | ✅ <sub><sup>[World inspection; Rise attribute editing; partial format coverage]</sup></sub>       | 711800 (World/Iceborne); 2818730 (Sunbreak); 2621987 (Rise, experimental) |
  
</div>
<br>
<br>

- **PAK File Extraction and Creation**  
  - REasy currently has the fastest PAK extraction system.
  - Support for single entry extraction.
  - Regex search in the file list is supported. 
 
- **3D Scene Viewing and Editing**
  
- **RSZ Extended File Viewing and Editing:**  
  - User, PFB and SCN files are supported with advanced editing.
  - Template Manager to export your favorite GameObjects and import them in different files (Exported GameObjects can be found in the "templates" directory in plaintext (JSON)).
  - Clipboard system allowing to copy paste array elements, components and GameObjects across different files (JSON serialized).
  - Community Templates browser where you can download templates from other people, rate them and upload your own for different games (accessible in Template Manager).
  - Up-to-date improved RSZ dumps for all games.
  - Obsolete RSZ file detector (available in >Tools)
  - Support for all versions of RSZ files dating from RE7.
  - And much more..
   
- **RSZ Diff Viewer:**  
  - Allows comparing of RSZ files. Currently, only SCN files are supported. 

- **Search Functionality:**  
  Search all files across directories for:
  - Specific text (UTF-16LE encoded)
  - 32-bit numbers (with hexadecimal display)
  - GUIDs (with conversion from standard format)
  - Specific RSZ field values

- **Project Manager:**
 
  Ability to create mods and export them as .PAK or Fluffy Manager .ZIP archive (File > Create Project).

-  **Backup System for Files**



## Guides:

- **Wiki:**  
  Accessible [here](https://github.com/seifhassine/REasy-Wiki/blob/main/README.md). Work in progress.
  
- **Adding New Flags to RE4R:**  
  I tested adding 22000 new flags (file size went from 2mb to ~16mb), and tried some of them randomly. Game was stable. At 50k added flags, it crashes when a gamesave is triggered. To determine the exact threshold, your testing and feedback are needed. But 20k should be more than enough. (I wrote a guide [here](https://www.nexusmods.com/residentevil42023/articles/346))

- **RE8:**
  [Modding Weapons and Items with REasy Editor](https://www.nexusmods.com/residentevilvillage/articles/45) by [matalayudasleazy](https://next.nexusmods.com/profile/matalayudasleazy?gameId=3669)

## Correctness

- All RSZ (.user, .pfb, .scn) files from most games are tested before release:
 
    [![Build and Package REasy](https://github.com/seifhassine/REasy/actions/workflows/build.yml/badge.svg)](https://github.com/seifhassine/REasy/actions/workflows/build.yml)


## RSZ Dumps:

- Under [/resources/data/dumps](https://github.com/seifhassine/REasy/tree/master/resources/data/dumps) you will find a list of updated RSZ templates for all games. 

## Installation

- Run build.bat

- Python dependencies are listed in requirements.txt

- Microsoft Visual C++ 14.0 or greater is required. Get it with "Microsoft C++ Build Tools": https://visualstudio.microsoft.com/visual-cpp-build-tools/

- The first build requires Git and network access to initialize GDeflateNet and fetch the pinned GDeflateCore sources. Later builds reuse the cached native build.

- Python 3.12+ is required.

- If build.bat complains about not having 3.12+, then run python --version to check which version is being used by default.

- If you want to run REasy.py, make sure you either use the `run_reasy.bat` batch script or `python setup.py build_ext --inplace
` beforehand.

If you want to run REasy on Linux and encounter the error "Aborted" on launch, try installing libxcb-cursor0 using apt-get. 

## Credits:

@alphazolam for the 010 RE templates.

@TrikzMe for RE's MurMurHash3 

@praydog, for making the RSZ JSON dumps and REF. 

@don on Discord for helping out with .exe debugging related stuff.

@shadowcookie for consulting with misc. stuff as well as many updated file format structures (REE Lib). 

@Ekey - PAK file decryption algorithms

@NSACloud for the MPLY flags on MHWILDS+ 

@brewedenhell for contributions to the [Wiki](https://github.com/seifhassine/REasy-Wiki/tree/main)

## Support REasy:

If you appreciate my work and would like to support the development of the tool, you can support me through this [link](https://linktr.ee/seifhassine)

## License, Contributions:

REasy is under MIT license.
You are wlecome to contribute to the project. I am currently active and will review PRs.

## Third-Party Components

This project uses **[PySide6](https://pypi.org/project/PySide6/)** (Qt for Python), licensed under **LGPL version 3**.
For more information, see:  
- [Qt Licensing Information](https://www.qt.io/licensing/)  
- [LGPL v3 License Text](https://www.gnu.org/licenses/lgpl-3.0.html)

The versioned EFX schemas include REE-Lib's [MIT notice](resources/data/efx/LICENSE).
The separate World EFX inspection program bundles MHW-EFX-Editor v0.7.7 code under
[GPL-3.0-or-later](resources/scripts/mhw_efx/LICENSE); its exact revision and scope
are recorded in [UPSTREAM.json](resources/scripts/mhw_efx/UPSTREAM.json).
Those components retain their own license notices.

## Explicit Content Attribution

REasy requests that it not be credited, attributed, or otherwise identified as a tool used to create sexually explicit, pornographic, or otherwise NSFW content.

## Responsible Use

REasy is intended for lawful modding, research, and preservation, primarily in offline and single-player environments. The project does not support cheating, unfair advantages in online games, interference with anti-cheat or online services, or unauthorized distribution of copyrighted material.

Related issues, contributions, or content may be removed from REasy-controlled platforms. REasy is not affiliated with or endorsed by Capcom. Users are responsible for complying with applicable laws and game terms.

This policy does not modify the rights granted under the MIT License.

## Sponsors
<table>
 <tbody>
  <tr>
   <td align="center"><img alt="[SignPath]" src="https://avatars.githubusercontent.com/u/34448643" height="30"/></td>
   <td>Free code signing on Windows provided by <a href="https://signpath.io/">SignPath.io</a>, certificate by <a href="https://signpath.org/">SignPath Foundation</a></td>
  </tr>
 </tbody>
</table>

