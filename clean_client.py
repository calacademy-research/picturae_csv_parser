"""Run a specimen CSV cleaner by source and input filename."""

import argparse
import logging


def build_parser():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbosity", action="count", default=argparse.SUPPRESS,
                        help="increase logging detail (repeat for debug)")
    parser = argparse.ArgumentParser(description=__doc__, parents=[common])
    sources = parser.add_subparsers(dest="source", required=True)

    pic = sources.add_parser("picturae", parents=[common], help="clean SHEET and COVER batches")
    pic.add_argument("input", help="SHEET filename, batch subfolder, or . for all of csv_batch")
    pic.add_argument("-t", "--tnrs-ignore", "--tnrs_ignore", action="store_true",
                     help="allow low TNRS scores (default: False)")
    pic.add_argument("-f", "--family-ignore", "--family_ignore", action="store_true",
                     help="skip missing-family validation")
    pic.add_argument("-vr", "--verify-region", "--verify_region", action="store_true",
                     help="check region as well as country (default: True)")
    pic.add_argument("-l", "--log-level", "--log_level", type=str.upper,
                     choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"))

    nfn = sources.add_parser("nfn", parents=[common], help="clean an NFN classification export")
    nfn.add_argument("input", help="classification CSV filename")
    nfn.add_argument("-c", "--collection", choices=("Botany_PIC", "iz", "ich"),
                     default="Botany_PIC")
    nfn.add_argument("-m", "--model", help="Ollama model (also configurable with OLLAMA_MODEL)")

    llama = sources.add_parser("labelllama", parents=[common], help="clean a LabelLlama OCR export")
    llama.add_argument("input", help="OCR result CSV filename")
    llama.add_argument("-cfg", "--config", default="Botany_PIC", help="Specify configuration")

    for subparser in (nfn, llama):
        subparser.add_argument("-hm", "--hemisphere", default="NorthWest",
                               choices=("NorthWest", "NorthEast", "SouthWest", "SouthEast"))
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    verbosity = getattr(args, "verbosity", 0)
    log_level = ("WARNING", "INFO", "DEBUG")[min(verbosity, 2)]
    if args.source == "picturae":
        log_level = args.log_level or (log_level if verbosity else "INFO")
    logging.basicConfig(level=log_level)

    # Import only the selected cleaner. Each has different service dependencies.
    if args.source == "picturae":
        from picturae_csv_create import CsvCreatePicturae
        from get_configs import get_config

        CsvCreatePicturae(config=get_config("Botany_PIC"), tnrs_ignore=args.tnrs_ignore,
                          family_ignore=args.family_ignore, verify_region=args.verify_region,
                          logging_level=log_level)

    elif args.source == "nfn":
        from nfn_csv_create import NfnCsvCreate
        cleaner = NfnCsvCreate(coll=args.collection, input_file=args.input, model=args.model,
                               hemisphere=args.hemisphere, logging_level=log_level)
        cleaner.run_all_methods()
    else:
        from label_llama_cleaner import LlamaClean

        LlamaClean(csv_path=args.input, hemisphere=args.hemisphere, config=args.config)


if __name__ == "__main__":
    main()
