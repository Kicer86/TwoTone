
import argparse
import logging
import os
import shutil
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import replace
from importlib import metadata

from overrides import override
from tqdm.contrib.logging import logging_redirect_tqdm

from .completion import build_bash_completion, is_bash_completion_current
from .tools import (
    concatenate,
    language_fixer,
    melt,
    merge,
    subtitles_fixer,
    transcode,
    utilities,
)
from .tools.tool import Plan, Tool, ToolRuntimeContext
from .tools.utils import (
    files_utils,
    generic_utils,
    input_validation,
    media_analysis,
    process_utils,
)

TOOLS = {
    "concatenate": (concatenate.ConcatenateTool(), "Concatenate multifile movies into one file", True),
    "language_fix": (language_fixer.LanguageFixerTool(), "Detect missing track languages and update MKV metadata.", True),
    "melt": (melt.MeltTool(), "Find same video files and combine them into one containg best of all copies.", False),
    "merge": (merge.MergeTool(), "Merge video files with corresponding subtitles into one MKV file", True),
    "subtitles_fix": (subtitles_fixer.FixerTool(), "Fixes some specific issues with subtitles. Do not use until you are sure it will help for your problems.", False),
    "transcode": (transcode.TranscodeTool(), "Transcode videos from provided directory preserving quality.", True),
    "utilities": (utilities.UtilitiesTool(), "Various smaller tools", False),
}


def _runtime_version_details() -> tuple[str, str | None]:
    try:
        version = metadata.version("twotone")
    except metadata.PackageNotFoundError:
        version = "unknown"

    source_dir = os.path.dirname(os.path.abspath(__file__))
    revision = None
    if shutil.which("git"):
        result = process_utils.start_process(
            "git",
            ["describe", "--always", "--dirty", "--long"],
            cwd=source_dir,
        )
        detected_revision = result.stdout.strip()
        if result.returncode == 0 and detected_revision:
            revision = detected_revision

    return version, revision


def _completion_version() -> str:
    version, revision = _runtime_version_details()
    if revision:
        return f"{version}+{revision}"
    return version


def _runtime_version_report() -> str:
    version, revision = _runtime_version_details()
    source_dir = os.path.dirname(os.path.abspath(__file__))
    launcher = os.path.abspath(os.path.expanduser(sys.argv[0]))
    lines = [
        f"TwoTone {version}",
        f"Launcher: {launcher}",
        f"Source: {source_dir}",
        f"Python: {sys.executable}",
    ]
    if revision:
        lines.append(f"Git: {revision}")

    return "\n".join(lines)

def _get_completion_dir() -> str:
    data_dir = os.environ.get("XDG_DATA_HOME", os.path.expanduser("~/.local/share"))
    return os.path.join(data_dir, "bash-completion", "completions")


def _write_completion(path: str, script: str) -> None:
    temporary_path = ""
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=os.path.dirname(path),
            prefix=".twotone-completion-",
            delete=False,
        ) as temporary_file:
            temporary_file.write(script)
            temporary_path = temporary_file.name
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)


def _install_completion(parser: argparse.ArgumentParser) -> None:
    completion_dir = _get_completion_dir()
    os.makedirs(completion_dir, exist_ok=True)
    destination = os.path.join(completion_dir, "twotone")

    script = build_bash_completion(parser, _completion_version())
    _write_completion(destination, script)

    print(f"Completion installed: {destination}")
    print("Open a new terminal for it to take effect.")


def _refresh_completion_if_installed(parser: argparse.ArgumentParser) -> None:
    destination = os.path.join(_get_completion_dir(), "twotone")
    if not os.path.exists(destination):
        return

    try:
        with open(destination, encoding="utf-8") as completion_file:
            header = completion_file.readline()
        version = _completion_version()
        if not is_bash_completion_current(header, version):
            _write_completion(destination, build_bash_completion(parser, version))
    except OSError:
        # Completion maintenance must never prevent the requested CLI operation.
        return


def _uninstall_completion() -> None:
    dest = os.path.join(_get_completion_dir(), "twotone")
    if os.path.exists(dest):
        os.remove(dest)
        print(f"Completion removed: {dest}")
    else:
        print("Completion was not installed.")


def _plan_item_count(plan: object) -> int | None:
    items = getattr(plan, "items", None)
    if items is None:
        return None
    try:
        return len(items)
    except TypeError:
        return None


def _should_perform_plan(
    args: argparse.Namespace,
    plan: Plan,
    logger: logging.Logger,
) -> bool:
    if plan.is_empty():
        if args.no_dry_run:
            logger.info("Nothing to do.")
        else:
            logger.info("Analysis complete: nothing to do.")
            if args.interactive:
                logger.info("Skipping perform.")
            else:
                logger.info("Dry run mode: analyze completed, skipping perform.")
        return False

    if args.no_dry_run:
        return True

    if not args.interactive:
        logger.info("Dry run mode: analyze completed, skipping perform.")
        return False

    plan_count = _plan_item_count(plan)
    if plan_count is None:
        logger.info("Analysis complete: ready to perform.")
    else:
        logger.info("Analysis complete: %d item(s) ready.", plan_count)

    try:
        answer = input("Proceed with perform? [y/N]: ").strip().lower()
    except EOFError:
        answer = ""

    if answer in {"y", "yes"}:
        logger.info("User confirmed. Starting perform.")
        return True

    logger.info("User aborted. Skipping perform.")
    return False


def _aggregate_media_analysis_requests(
    requests: Iterable[media_analysis.MediaAnalysisRequest],
) -> tuple[media_analysis.MediaAnalysisRequest, ...]:
    aggregated: dict[str, media_analysis.MediaAnalysisRequest] = {}
    labels: dict[str, list[str]] = {}

    for request in requests:
        key = os.path.realpath(request.path)
        existing = aggregated.get(key)
        if existing is None:
            aggregated[key] = request
            labels[key] = [request.label]
        else:
            if request.label not in labels[key]:
                labels[key].append(request.label)
            aggregated[key] = media_analysis.MediaAnalysisRequest(
                path=existing.path,
                label=", ".join(labels[key]),
                features=existing.features | request.features,
            )

    return tuple(aggregated.values())


def _prepare_media_analysis_for_perform(
    tool: Tool,
    plan: Plan,
    context: ToolRuntimeContext,
    required_tools: set[str],
    logger: logging.Logger,
) -> None:
    declared_requests = tuple(tool.media_analysis_requests(plan))
    requests = _aggregate_media_analysis_requests(declared_requests)
    if len(requests) < len(declared_requests):
        logger.debug(
            "Aggregated %d media analysis request(s) into %d file-level request(s).",
            len(declared_requests),
            len(requests),
        )
    if requests and "ffmpeg" not in required_tools:
        process_utils.ensure_tools_exist(["ffmpeg"], logger)

    matching_features = media_analysis.MediaAnalysisFeature.MATCHING
    timeline_stage = bool(requests) and all(
        request.features & matching_features == matching_features
        for request in requests
    )
    stage_name = "timeline data" if timeline_stage else "media data"
    stage_title = stage_name.capitalize()
    file_word = "file" if len(requests) == 1 else "files"
    if requests:
        logger.info(
            "Preparing %s for %d %s.",
            stage_name,
            len(requests),
            file_word,
        )

    for request_index, request in enumerate(requests, start=1):
        progress_label = f"file {request_index}/{len(requests)} — {request.label}"
        logger.info("Preparing %s: %s", stage_name, progress_label)
        context.media_analysis.fulfill(
            replace(request, label=progress_label),
            raise_on_error=True,
        )

    if requests:
        logger.info(
            "%s ready: %d %s prepared.",
            stage_title,
            len(requests),
            file_word,
        )


def _warn_before_deleting_inputs(destructive: bool, logger: logging.Logger) -> None:
    if not destructive:
        return

    logger.warning(
        "Successful operation will delete input files. Press Ctrl+C now to stop and make a backup."
    )
    for seconds_left in range(10, 0, -1):
        logger.warning("Starting in %d second(s)...", seconds_left)
        time.sleep(1)


class CustomParserFormatter(argparse.HelpFormatter):
    @override
    def _split_lines(self, text: str, width: int) -> list[str]:
        return text.splitlines()

    @override
    def _get_help_string(self, action: argparse.Action) -> str:
        help_str = action.help or ""
        if '%(default)' not in help_str:
            if action.default is not argparse.SUPPRESS and action.default is not None:
                help_str += f' (default: {action.default})'
        return help_str


def _create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog = 'twotone',
        description='Videos manipulation toolkit. '
                    'By default all tools do nothing but showing what would be done.\n'
                    'Use --no-dry-run option to perform actual operation.\n'
                    'Please mind that ALL source files will be modified in place, so consider making a backup.\n'
                    'It is safe to stop any tool with ctrl+c - it will quit '
                    'gracefully in a while.',
        formatter_class=CustomParserFormatter
    )

    parser.add_argument("--verbose",
                        action="store_true",
                        help="Enable verbose output")
    parser.add_argument("--quiet",
                        action="store_true",
                        help="Disable all output")
    parser.add_argument("--no-dry-run", "-r",
                        action='store_true',
                        default=False,
                        help='Perform actual operation.')
    parser.add_argument("--interactive", "-i",
                        action="store_true",
                        help="Show analysis report and ask whether to perform.")
    parser.add_argument(
        "--skip-delete-warning",
        action="store_true",
        help="Skip the warning and five-second delay before tools that delete input files.",
    )
    parser.add_argument(
        "--working-dir",
        "-w",
        default=None,
        help="Directory for temporary files.\n"
             f"Defaults to a per-run subdirectory of {generic_utils.get_twotone_working_dir()}.\n"
             "A provided directory is used as given and must be new or empty.",
    )
    parser.add_argument(
        "--keep-wd",
        action="store_true",
        help="Keep the working directory and its intermediate files for inspection.",
    )
    parser.add_argument(
        "--validate-inputs",
        choices=[mode.value for mode in input_validation.ValidationMode],
        default=input_validation.ValidationMode.FULL.value,
        help="Validate every analyzed input file before execution. Full validation decodes audio and video once per unchanged file.",
    )
    parser.add_argument(
        "--validation-cache-dir",
        default=None,
        help="Directory used to cache input-validation results.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Show version and runtime source details, then exit.",
    )
    parser.add_argument(
        "--install-completion",
        action="store_true",
        help="Install bash tab-completion and exit.",
    )
    parser.add_argument(
        "--uninstall-completion",
        action="store_true",
        help="Remove bash tab-completion and exit.",
    )
    subparsers = parser.add_subparsers(dest="tool", help="Available tools:")

    for tool_name, (tool, desc, _) in TOOLS.items():
        tool_parser = subparsers.add_parser(
            tool_name,
            help=desc,
            formatter_class=CustomParserFormatter
        )
        tool.setup_parser(tool_parser)

    return parser


def execute(argv: list[str]) -> None:
    parser = _create_parser()
    completion_actions = {"--install-completion", "--uninstall-completion"}
    if completion_actions.isdisjoint(argv):
        _refresh_completion_if_installed(parser)
    args = parser.parse_args(args = argv)

    if args.version:
        print(_runtime_version_report())
        return
    if args.install_completion:
        _install_completion(parser)
        return
    if args.uninstall_completion:
        _uninstall_completion()
        return

    if args.tool is None:
        parser.print_help()
        sys.exit(1)
    if args.no_dry_run and args.interactive:
        parser.error("Use either --no-dry-run or --interactive, not both.")

    logger = logging.getLogger("TwoTone")

    if args.verbose:
        logger.setLevel(logging.DEBUG)

    if args.quiet:
        logger.setLevel(logging.CRITICAL)

    if args.tool in TOOLS:
        tool, _, destructive = TOOLS[args.tool]

        if (args.no_dry_run or args.interactive) and not args.skip_delete_warning:
            _warn_before_deleting_inputs(destructive, logger.getChild(args.tool))

        with logging_redirect_tqdm(), \
             files_utils.open_workspace(
                 args.working_dir,
                 generic_utils.get_twotone_working_dir(),
                 keep=args.keep_wd,
                 logger=logger,
            ) as workspace:
            tool_logger = logger.getChild(args.tool)
            validation_policy = input_validation.InputValidationPolicy(input_validation.ValidationMode(args.validate_inputs))
            interruption = generic_utils.InterruptibleProcess(tool_logger)
            context = ToolRuntimeContext(
                workspace=workspace,
                interruption=interruption,
                media_analysis=media_analysis.MediaAnalysisSession(
                    workspace,
                    interruption,
                    tool_logger.getChild("MediaAnalysis"),
                ),
            )

            required_tools = tool.required_tools() | validation_policy.required_tools()
            process_utils.ensure_tools_exist(sorted(required_tools), tool_logger)

            plan = tool.analyze(
                args,
                logger=tool_logger,
                context=context,
            )

            validation_report = input_validation.InputValidator(
                validation_policy,
                tool_logger,
                args.validation_cache_dir,
                media_analysis_session=context.media_analysis,
            ).validate(
                tool.input_validation_targets(plan),
            )

            if not validation_report.is_valid:
                plan.render(tool_logger)
                validation_report.render(tool_logger)
                tool_logger.error("Input validation failed. Skipping perform.")
                return

            plan.render(tool_logger)
            if not _should_perform_plan(args, plan, tool_logger):
                return

            _prepare_media_analysis_for_perform(
                tool,
                plan,
                context,
                required_tools,
                tool_logger,
            )
            tool.perform(
                args,
                logger=tool_logger,
                context=context,
                plan=plan,
            )
    else:
        logger.error(f"Error: Unknown tool {args.tool}")
        sys.exit(1)


class CustomLoggerFormatter(logging.Formatter):
    grey = "\x1b[38;20m"
    yellow = "\x1b[33;20m"
    red = "\x1b[31;20m"
    bold_red = "\x1b[31;1m"
    reset = "\x1b[0m"
    format_txt = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"

    FORMATS = {
        logging.DEBUG: grey + format_txt + reset,
        logging.INFO: grey + format_txt + reset,
        logging.WARNING: yellow + format_txt + reset,
        logging.ERROR: red + format_txt + reset,
        logging.CRITICAL: bold_red + format_txt + reset
    }

    @override
    def format(self, record: logging.LogRecord) -> str:
        log_fmt = self.FORMATS.get(record.levelno)
        formatter = logging.Formatter(log_fmt)
        return formatter.format(record)


def main() -> None:
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(CustomLoggerFormatter())

    logging.basicConfig(level=logging.INFO, handlers=[console_handler])
    logger = logging.getLogger("TwoTone")

    try:
        execute(sys.argv[1:])
    except RuntimeError as e:
        logger.error(f"Error occurred: {e}. Terminating")
    except ValueError as e:
        print(f"error: {e}")

if __name__ == '__main__':
    main()
