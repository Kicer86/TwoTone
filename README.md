## Tools for Batch Video File Manipulations

### Overview

**TwoTone** is a versatile tool with various subtools for batch video file manipulations.

### Installation

```bash
pip install -e .
```

This installs TwoTone in editable mode: the `twotone` command appears on PATH, and any code changes take effect immediately without reinstalling.

### Running TwoTone

```bash
twotone <global options> <tool-name> <tool-specific options>
```

### Shell Autocompletion (bash)

```bash
twotone --install-completion
```

Open a new terminal. Tab-completion now works:

```
twotone <TAB>           → concatenate, language_fix, melt, merge, ...
twotone --<TAB>         → --verbose, --quiet, --no-dry-run, ...
twotone merge --<TAB>   → merge-specific arguments
```

To remove: `twotone --uninstall-completion`

After upgrading TwoTone, the next regular `twotone` invocation refreshes the installed completion automatically. Existing shells load the refreshed commands on the next completion request.

### Getting Help

To see a list of global options, available tools, and their descriptions:

```bash
twotone --help
```

To get help for a specific tool:

```bash
twotone <tool-name> --help
```

### Important Notes

Dry Run Mode: all tools run in a dry run mode by default (no files are being modified). Use the -r or --no-dry-run global option to perform actual operation. In live run mode most tools remove their input files after successful processing.<br/>
It is safe to stop execution with ctrl+c. All tools handle proper signal and will stop as soon as possible.<br/>
Working Directory: by default temporary files live in a per-run subdirectory of the operating system's user data location for the application, cleaned up automatically. Use -w or --working-dir to point at a custom directory - it is then used exactly as given (no per-run subdirectory) and removed whole when the run finishes. Because the whole directory is deleted on exit, twotone refuses to start if the given directory already exists and is not empty, so a run never wipes pre-existing data. With --keep-wd nothing is deleted from the working directory (and this non-empty check is lifted), which preserves all intermediate files (frames, audio segments, debug dumps) for inspection.<br/>

Data Safety: Always back up your data before using any tool, as source files may be deleted during processing.

### Available Tools
#### Merge Video Files with Subtitles into MKV Files

The merge tool searches for movie and subtitle files and merges them into a single MKV file.

By default, subtitles are added without a language label. You can specify a language with the --language option.

For a full list of options:

```bash
twotone merge --help
```

#### Fix Missing Track Languages

The language_fix tool scans MKV files and fills missing language metadata for subtitle tracks by extracting them and running language detection. It can also infer audio track language from the track name (use --audio to enable; heuristic may be inaccurate).

```bash
twotone language_fix --help
```

#### Automatic Video transcoding

The transcode tool transcodes videos using the x265 codec.

It takes a video directory as an input and determines the optimal CRF for each video by comparing the original and encoded versions.
The script aims to achieve a quality level where SSIM ≈ 0.98 (by default).

For a full list of options:

```bash
twotone transcode --help
```

#### Movies concatenation

The concatenate tool accepts either a directory or an explicit list of video files. For a directory, it recursively finds movie files which seem to be split into a few files (like CD1, CD2 etc) and glues each group into one file. For explicit files, it preserves their argument order; provide the output path with `--output`.

```bash
twotone concatenate part-1.mkv part-2.mkv --output movie.mkv
```

```bash
twotone concatenate --help
```

#### Combine Duplicate Videos (melt)

The melt tool scans for duplicate video files and creates a single output using the best quality segments from each copy. Duplicates can be provided manually or taken from a Jellyfin server. Input files are kept intact by default.

Use FFmpeg and ffprobe 9.1 or newer for `melt`. Older versions can fail on valid inputs or introduce timing errors. If either version is older or cannot be identified, `melt` warns once and continues.

```bash
twotone melt --help
```

<details>
<summary>Technical references for melt contributors</summary>

- **Input timing.** [FFmpeg stream copying](https://ffmpeg.org/ffmpeg.html#Streamcopy),
  [frame-rate conversion](https://ffmpeg.org/ffmpeg-filters.html#fps) and the
  [Matroska element definitions](https://www.matroska.org/technical/elements.html)
  explain why remuxing, repeating a displayed image and accounting for codec delay
  require separate handling.
- **Picture geometry.** [Lowe, Distinctive Image Features from Scale-Invariant Keypoints](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)
  describes local feature matching across scale changes.
  [ViSiL](https://arxiv.org/abs/1908.07410) explores regional similarity across video sequences.
- **Matching different edits.** [Tan et al., Temporal Network](https://ink.library.smu.edu.sg/sis_research/6319/)
  models multiple partial matches. [Kappeler et al., Block Based Video Alignment](https://miliadis.github.io/papers/ICIP_video_align.pdf)
  uses keyframes to narrow the search for frame-level correspondences in full-length films.
- **Implementations to compare.** [VCSL](https://github.com/alipay/VCSL) provides
  segment localization benchmarks. [vs_align](https://github.com/pifroggi/vs_align)
  demonstrates spatial and temporal alignment in VapourSynth.

These are design references. Running melt does not require the research implementations.

</details>

#### Miscellaneous utilities

The utilities tool groups smaller helpers. Currently it provides the *scenes* subtool for extracting frames from a video and saving them into per-scene folders.

```bash
twotone utilities scenes --help
```
