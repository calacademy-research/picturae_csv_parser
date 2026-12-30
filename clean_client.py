"""Run a specimen CSV cleaner by source and input filename."""

import argparse
from get_configs import get_config
from directory_utils import ensure_dirs


def build_parser():
    """gathers parameters for each cleaning script"""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbosity", action="count", default=argparse.SUPPRESS,
                        help="increase logging detail (repeat for debug)")
    parser = argparse.ArgumentParser(description=__doc__, parents=[common])
    projects = parser.add_subparsers(dest="project", required=True)
    collection = parser.add_argument("-c", "--collection", choices=("Botany", "iz", "ich"), required=True)

    pic = projects.add_parser("picturae", parents=[common], help="clean SHEET and COVER batches")
    pic.add_argument("-t", "--tnrs-ignore", "--tnrs_ignore", action="store_true",
                     default=False, help="allow low TNRS scores (default: False)")
    pic.add_argument("-f", "--family-ignore", "--family_ignore", action="store_true",
                     default=False, help="skip missing-family validation")
    pic.add_argument("-vr", "--verify-region", "--verify_region", action="store_true",
                     help="check region as well as country (default: True)")

    nfn = projects.add_parser("nfn", parents=[common], help="clean an NFN classification export")
    nfn.add_argument("input", help="classification CSV filename")
    nfn.add_argument("-m", "--model", help="Ollama model (also configurable with OLLAMA_MODEL)")

    llama = projects.add_parser("labelllama", parents=[common], help="clean a LabelLlama OCR export")
    llama.add_argument("input", help="OCR result CSV filename")

    for subparser in (nfn, llama):
        subparser.add_argument("-hm", "--hemisphere", default="NorthWest",
                               choices=("NorthWest", "NorthEast", "SouthWest", "SouthEast"))
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    config = get_config(args.collection)
    ensure_dirs(config)
    source = args.source
    verbosity = getattr(args, "verbosity", 0)
    log_level = ("WARNING", "INFO", "DEBUG")[min(verbosity, 2)]

    # Import only the selected cleaner. Each has different service dependencies.
    if source == "picturae":
        from picturae_clean import PicturaeClean
        PicturaeClean(config=args.collection, tnrs_ignore=args.tnrs_ignore, family_ignore=args.family_ignore,
                      verify_region=args.verify_region, logging_level=log_level)

    elif source == "nfn":
        from nfn_clean import NfnClean
        cleaner = NfnClean(config=args.collection, input_file=args.input, model=args.model,
                           hemisphere=args.hemisphere, logging_level=log_level)
        cleaner.run_all_methods()

    elif source == "labelllama":
        from label_llama_cleaner import LlamaClean

        LlamaClean(csv_path=args.input, hemisphere=args.hemisphere, config=args.collection)
    else:
        raise ValueError(f"Unknown source: {args.source!r}")


if __name__ == "__main__":
    main()
