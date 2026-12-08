"""Command-line options shared by L2 Judge training and manifest conversion."""
import argparse


def _parse_bool(value):
    value = value.lower()
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def add_no_direct_kv_argument(parser):
    parser.add_argument("--no-direct-kv", nargs="?", type=_parse_bool, const=True, default=False,
                        metavar="{true,false}", help="rerun Atom from raw L2 requests when set or true; "
                        "use dataset KV when omitted or false")
