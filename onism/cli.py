"""Command line: analyze, band, next, cloud-steps, ledger, check-quality, check-helper, setup-helper, condense, refresh-prices
and refresh-catalog."""

import argparse
import os
import sys

from . import __version__
from .errors import OnismError

EXIT_USAGE = 2
EXIT_PIPE = 141  # the reader of the output (for example `head`) closed the pipe; 128 + SIGPIPE, the status a shell reports for it


def build_parser():
    parser = argparse.ArgumentParser(prog="onism", description="Find which AI tasks to keep hosted, run locally or try with a smaller model.",
                                     epilog="Start with onism demo or run onism analyze --ask for your own history.")
    parser.add_argument("--version", action="version", version=f"onism {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    from . import advisor, advisor_cloudsteps, advisor_condense, advisor_helper, advisor_ledger, advisor_next, advisor_validate
    from . import advisor_band, advisor_demo
    demo = sub.add_parser("demo", help="try a synthetic example offline without reading your history")
    demo.add_argument("--share", action="store_true", help="preview the short sharing format with invented data")
    demo.set_defaults(func=advisor_demo.run)
    advisor.register(sub)
    advisor_band.register(sub)
    advisor_cloudsteps.register(sub)
    advisor_next.register(sub)
    advisor_ledger.register(sub)
    advisor_validate.register(sub)
    advisor_helper.register(sub)
    advisor_condense.register(sub)
    return parser


def _silence_stdout():
    """Point standard output at the null device. After a broken pipe Python would fail again, with a message of its own,
    when it flushes what is left in the buffer as the process ends."""
    try:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):  # standard output has no file descriptor (it is captured)
        sys.stdout = open(os.devnull, "w", encoding="utf-8")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        code = args.func(args)
        sys.stdout.flush()  # a pipe that closed before the last of the output is found out here, not after main returns
        return code
    except OnismError as exc:
        print(f"onism: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except BrokenPipeError:
        _silence_stdout()
        return EXIT_PIPE


if __name__ == "__main__":
    sys.exit(main())
