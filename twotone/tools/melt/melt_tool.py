import argparse
import logging
import math
import os
import re
from collections.abc import Iterable

from overrides import override

from ..tool import EmptyPlan, Plan, Tool, ToolRuntimeContext
from ..utils import input_validation, media_analysis, process_utils
from .duplicates_source import DuplicatesSource
from .jellyfin import JellyfinSource
from .melt_analyzer import MeltAnalyzer
from .melt_cache import MeltCache
from .melt_common import _split_path_fix
from .melt_performer import MeltPerformer
from .melt_plan import MeltPlan
from .mapping_validation import DEFAULT_MAX_TEMPORARY_FRAME_OFFSET
from .static_source import StaticSource


def _warn_about_ffmpeg_versions(logger: logging.Logger) -> None:
    minimum = (9, 1)
    issues = []
    for tool in ("ffmpeg", "ffprobe"):
        result = process_utils.start_process(tool, ["-version"])
        banner = re.match(rf"{tool} version (\S+)", result.stdout)
        if result.returncode or not banner:
            issues.append(f"{tool} (unknown version)")
            continue

        version = banner[1]
        release = re.fullmatch(r"n?([0-9]+)\.([0-9]+)(?:\.[0-9]+)?(?:[-+].*)?", version)
        if release:
            if (int(release[1]), int(release[2])) < minimum:
                issues.append(f"{tool} {version}")
        else:
            issues.append(f"{tool} {version} (unknown version)")

    if issues:
        logger.warning(
            "MELT will continue with %s. Even valid inputs may fail unexpectedly or have timing errors. "
            "Upgrade to FFmpeg and ffprobe %d.%d or newer.",
            ", ".join(issues), *minimum,
        )


def _temporary_frame_offset_limit(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a number") from error
    minimum = DEFAULT_MAX_TEMPORARY_FRAME_OFFSET
    if not math.isfinite(parsed) or parsed < minimum:
        raise argparse.ArgumentTypeError(
            f"must be a finite number greater than or equal to {minimum:g}"
        )
    return parsed


class RequireJellyfinServer(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, "jellyfin_server", None) is None:
            parser.error(f"{option_string} requires --jellyfin-server to be specified")
        setattr(namespace, self.dest, values)


class InputAction(argparse.Action):
    """Appends a new input entry dict to namespace.input_entries."""
    def __call__(self, parser, namespace, values, option_string=None):
        entries = getattr(namespace, self.dest, None) or []
        entries.append({'path': values})
        setattr(namespace, self.dest, entries)


class PerInputMetadataAction(argparse.Action):
    """Attaches a metadata value to the most recently added -i/--input entry."""
    def __call__(self, parser, namespace, values, option_string=None):
        entries = getattr(namespace, 'input_entries', None)
        if not entries:
            parser.error(f"{option_string} must be specified after -i/--input")
        entries[-1][self.dest] = values


class PerInputFlagAction(argparse.Action):
    """Attaches a boolean metadata flag to the most recently added -i/--input entry."""
    def __call__(self, parser, namespace, values, option_string=None):
        entries = getattr(namespace, 'input_entries', None)
        if not entries:
            parser.error(f"{option_string} must be specified after -i/--input")
        entries[-1][self.dest] = True


class MeltTool(Tool):
    REQUIRED_TOOLS = ("ffmpeg", "ffprobe", "mkvextract", "mkvmerge")

    def __init__(self) -> None:
        super().__init__()
        self.parser: argparse.ArgumentParser | None = None

    @override
    def setup_parser(self, parser: argparse.ArgumentParser):
        self.parser = parser

        jellyfin_group = parser.add_argument_group("Jellyfin source")
        jellyfin_group.add_argument('--jellyfin-server',
                                    help='URL to the Jellyfin server which will be used as a source of video files duplicates')
        jellyfin_group.add_argument('--jellyfin-token',
                                    action=RequireJellyfinServer,
                                    help='Access token (http://server:8096/web/#/dashboard/keys)')
        jellyfin_group.add_argument('--jellyfin-path-fix',
                                    action=RequireJellyfinServer,
                                    help='Specify a replacement pattern for file paths to ensure "melt" can access Jellyfin video files.\n\n'
                                         '"Melt" requires direct access to video files. If Jellyfin is not running on the same machine as "melt",\n'
                                         'you need to set up network access to Jellyfin’s video storage and specify how paths should be resolved.\n\n'
                                         'For example, suppose Jellyfin runs on a Linux machine where the video library is stored at "/srv/videos" (a shared directory).\n'
                                         'If "melt" is running on another Linux machine that accesses this directory remotely at "/mnt/shared_videos,"\n'
                                         'you need to map "/srv/videos" (Jellyfin’s path) to "/mnt/shared_videos" (the path accessible on the machine running "melt").\n\n'
                                         'In this case, use: --jellyfin-path-fix \\"/srv/videos\\",\\"/mnt/shared_videos\\" to define the replacement pattern.' \
                                         'Please mind that \\ to preserve \" are crucial')

        manual_group = parser.add_argument_group("Manual input source")
        manual_group.add_argument('-t', '--title',
                                  help='Video (movie or series when directory is provided as an input) title.')
        manual_group.add_argument('-i', '--input', dest='input_entries', action=InputAction,
                                  help='Add an input video file or directory with video files (can be specified multiple times).\n'
                                       'Per-input metadata can be specified with --audio-lang, --audio-prod-lang,\n'
                                       '--subtitle-lang, --use-video, and --keep-all-audio-subtitle-streams\n'
                                       'flags placed after each -i.\n\n'
                                       'Example of usage:\n'
                                       '-i some/path/file.mp4 --audio-lang jp -i some/path/file2.mp4 --audio-lang eng\n\n'
                                       'If files are provided with this option, all of them are treated as duplicates of given title.\n'
                                       'If directories are provided, a \'series\' mode is being used and melt will list and sort files from each dir, and corresponding '
                                       'files from provided directories will be grouped as duplicates.\n'
                                       'If only one directory is provided as input, all files found inside will be treated as duplicates of the title.\n'
                                       'No other scenarios and combinations of inputs are supported.')
        manual_group.add_argument('--audio-lang', dest='audio_lang', action=PerInputMetadataAction,
                                  default=argparse.SUPPRESS,
                                  help='Audio language for the preceding -i input (e.g., eng, de, pl).\n'
                                       'Can be specified after each -i to set different languages per input.')
        manual_group.add_argument('--audio-prod-lang', dest='audio_prod_lang', action=PerInputMetadataAction,
                                  default=argparse.SUPPRESS,
                                  help='Original/production audio language for the preceding -i input.')
        manual_group.add_argument('--subtitle-lang', dest='subtitle_lang', action=PerInputMetadataAction,
                                  default=argparse.SUPPRESS,
                                  help='Subtitle language for the preceding -i input.\n'
                                       'Can be specified after each -i to set different languages per input.')
        manual_group.add_argument('--use-video', dest='use_video', action=PerInputFlagAction,
                                  nargs=0,
                                  default=argparse.SUPPRESS,
                                  help='Use video stream(s) from the preceding -i input as the output video.')
        manual_group.add_argument('--keep-all-audio-subtitle-streams', dest='keep_all_audio_subtitle_streams',
                                  action=PerInputFlagAction,
                                  nargs=0,
                                  default=argparse.SUPPRESS,
                                  help='Keep all audio and subtitle streams from the preceding -i input,\n'
                                       'even if their language is unknown. Streams from other inputs are\n'
                                       'only used when kept inputs do not already cover the same language.')
        manual_group.add_argument('--force-all-streams', dest='force_all_streams', action=PerInputFlagAction,
                                  nargs=0,
                                  default=argparse.SUPPRESS,
                                  help='Deprecated alias for --keep-all-audio-subtitle-streams.')

        # global options
        parser.add_argument('-o', '--output-dir',
                            help="Directory for output files",
                            required = True)

        parser.add_argument('--allow-video-timeline-mismatch', '--allow-length-mismatch',
                            dest='allow_video_timeline_mismatch', action='store_true',
                            help='[EXPERIMENTAL] Allow matching video sources whose common content has different '\
                                 'timeline placement, duration, or one constant playback speed.\n'
                                 'At verified internal edits, skip source-only material and split text subtitles.\n'
                                 'This may require additional processing that can consume significant time and disk space.')

        parser.add_argument(
            '--max-temporary-frame-offset',
            type=_temporary_frame_offset_limit,
            default=DEFAULT_MAX_TEMPORARY_FRAME_OFFSET,
            metavar='FRAMES',
            help=(
                'Maximum temporary video frame-offset excursion accepted when an adjacent opposite step '
                'returns to exactly the same outer offset (default: %(default)s). This limit does not '
                'authorize unverified cuts or changes in playback speed.'
            ),
        )

        parser.add_argument('--fill-audio-gaps', action='store_true',
                            help='Fill uncovered intros, internal gaps and outros with the selected base audio.\n'
                                 'By default uncovered intervals are silent.')

        parser.add_argument('--cache-dir',
                            help='Directory for caching expensive per-video operations (scene detection, '
                                 'frame probing, frame extraction). Speeds up repeated runs on the same input files. '
                                 'Cache is invalidated automatically when the input file changes.')

    @override
    def media_analysis_requests(
        self,
        plan: Plan,
    ) -> Iterable[media_analysis.MediaAnalysisRequest]:
        if not isinstance(plan, MeltPlan):
            return ()
        return plan.media_analysis_requests()

    @override
    def input_validation_targets(
        self,
        plan: Plan,
    ) -> Iterable[input_validation.InputValidationTarget]:
        if not isinstance(plan, MeltPlan):
            return super().input_validation_targets(plan)
        return plan.input_validation_targets()

    @override
    def analyze(self, args, logger: logging.Logger, context: ToolRuntimeContext) -> Plan:
        _warn_about_ffmpeg_versions(logger)
        if args.cache_dir:
            context.media_analysis.set_persistent_cache(
                MeltCache(args.cache_dir, logger.getChild("cache")),
            )
        data_source: DuplicatesSource | None = None
        display_roots: tuple[str, ...] = ()
        parser = self.parser
        if parser is None:
            raise RuntimeError("Parser not initialized. Call setup_parser before analyze.")

        # Build data source based on arguments
        path_fix: tuple[str, str] | None = None
        if args.jellyfin_server:
            path_fix_list = _split_path_fix(args.jellyfin_path_fix) if args.jellyfin_path_fix else None

            if path_fix_list and len(path_fix_list) != 2:
                parser.error(f"Invalid content for --jellyfin-path-fix argument. Got: {path_fix_list}")

            if path_fix_list:
                path_fix = (path_fix_list[0], path_fix_list[1])

            data_source = JellyfinSource(interruption = context.interruption,
                                         url = args.jellyfin_server,
                                         token = args.jellyfin_token,
                                         path_fix = path_fix,
                                         logger = logger.getChild("JellyfinSource"))
        elif args.input_entries:
            title = args.title
            input_entries = args.input_entries
            display_roots = tuple(entry['path'] for entry in input_entries)

            if not title:
                parser.error("Missing required option: --title")

            src = StaticSource(interruption=context.interruption)

            for entry in input_entries:
                path = entry['path']

                if not os.path.exists(path):
                    raise ValueError(f"Path {path} does not exist")

                src.add_entry(title, path)

                if entry.get('force_all_streams') is not None:
                    logger.warning(
                        "--force-all-streams is deprecated; use --keep-all-audio-subtitle-streams instead."
                    )
                    entry['keep_all_audio_subtitle_streams'] = True

                for key in (
                    'audio_lang',
                    'audio_prod_lang',
                    'subtitle_lang',
                    'keep_all_audio_subtitle_streams',
                    'use_video',
                ):
                    value = entry.get(key)
                    if value is not None:
                        src.add_metadata(path, key, value)

            data_source = src

        if not data_source:
            logger.info("No input source specified. Nothing to analyze.")
            return EmptyPlan()

        logger.debug("Collecting duplicates for analysis")
        duplicates_raw = data_source.collect_duplicates()
        duplicates = {title: list(files) for title, files in duplicates_raw.items()}

        analyzer = MeltAnalyzer(
            logger,
            data_source,
            context,
            args.allow_video_timeline_mismatch,
        )

        analysis = analyzer.analyze_duplicates(
            duplicates,
            display_roots=display_roots,
        )

        return MeltPlan(
            items=tuple(analysis),
            output_dir=args.output_dir,
        )

    @override
    def perform(self, args, logger: logging.Logger, context: ToolRuntimeContext, plan: Plan) -> None:
        if not isinstance(plan, MeltPlan):
            raise TypeError(f"Expected MeltPlan, got {type(plan).__name__}")

        cache = MeltCache(args.cache_dir, logger.getChild("cache")) if args.cache_dir else None
        performer = MeltPerformer(
            logger,
            context,
            plan.output_dir,
            cache=cache,
            fill_audio_gaps=args.fill_audio_gaps,
            max_temporary_frame_offset=args.max_temporary_frame_offset,
        )
        performer.process_duplicates(plan.items)
