"""picturae_csv_create: this file is for wrangling and creating the dataframe
   and csv with the parsed fields required for upload, in picturae_import.
   Uses TNRS (Taxonomic Name Resolution Service) in taxon_check/test_TNRS.R
   to catch spelling mistakes, mis-transcribed taxa.
   Source for taxon names at IPNI (International Plant Names Index): https://www.ipni.org/ """
import argparse
import csv
import os.path
import shutil
import tempfile

from taxon_parse_utils import *
from gen_import_utils import *
from string_utils import *
from os import path
from sql_csv_utils import SqlCsvTools
from specify_db import SpecifyDb
import logging
from get_configs import get_config
from taxon_tools.BOT_TNRS import iterate_taxon_resolve
from image_client import ImageClient
from coordinate_parser.parser import parse_coordinate
import re
import math
import pandas as pd
import numpy as np
import geopandas as gpd
from postGIS.post_gis_search import GadmLookup
from geo_utils import apply_crs_exceptions
from pathlib import Path

class IncorrectTaxonError(Exception):
    pass


class InvalidFilenameError(Exception):
    pass


class CsvCreatePicturae:
    def __init__(self, config, tnrs_ignore, logging_level, verify_region, family_ignore=False,):
        self.input_path = config.INPUT_DIR.replace("<name>", "picturae")
        self.output_dir = config.OUTPUT_DIR.replace("<name>", "picturae")
        if not self.input_path.exists():
            raise FileNotFoundError(f"Picturae input does not exist: {self.input_path}")
        batch_dir = self.input_path if self.input_path.is_dir() else self.input_path.parent
        # Keep the verbatim-date sidecar in one location across single-date and folder runs.
        self.dir_path = batch_dir
        self.tnrs_ignore = str_to_bool(tnrs_ignore)
        self.verify_region = str_to_bool(verify_region)
        self.family_ignore = family_ignore
        self.picturae_config = config
        self.specify_db_connection = SpecifyDb(self.picturae_config)
        self.image_client = ImageClient(config=self.picturae_config)
        self.logger = logging.getLogger("CsvCreatePicturae")
        self.logger.setLevel(logging_level)
        self.init_all_vars()

        self.run_all()

    def get_first_digits_from_filepath(self, filepath, field_size=9):
        basename = os.path.basename(filepath)
        ints = re.findall(r'\d+', basename)
        if len(ints) == 0:
            raise InvalidFilenameError("Can't get barcode from filename")
        int_digits = int(ints[0])
        string_digits = f"{int_digits}"
        string_digits = string_digits.zfill(field_size)
        self.logger.debug(f"extracting digits from {filepath} to get {string_digits}")
        return string_digits

    def init_all_vars(self):
        """init_all_vars:to use for testing and decluttering init function,
                           initializes all class level variables  """

        self.cover_list = []

        self.sheet_list = []

        self.manifest_list = []

        self.path_prefix = os.path.join(self.picturae_config.PREFIX, "")

        # setting up alternate csv tools connections
        self.sql_csv_tools = SqlCsvTools(config=self.picturae_config, logging_level=self.logger.getEffectiveLevel())

        self.manifest_cols = ['TYPE', 'FOLDER-BARCODE', 'SPECIMEN-BARCODE', 'FAMILY', 'BARCODE_2', "TIMESTAMP", "PATH"]

        # intializing parameters for database upload
        init_list = ['taxon_id', 'barcode',
                     'collector_number', 'collecting_event_guid',
                     'collecting_event_id',
                     'determination_guid', 'collection_ob_id', 'collection_ob_guid',
                     'name_id', 'family', 'gen_spec_id', 'family_id',
                     'records_dropped']

        for param in init_list:
            setattr(self, param, None)

    @staticmethod
    def _batch_date(csv_path):
        """Read YYYYMMDD from a SHEET or COVER filename."""
        match = re.search(r"(?<!\d)(\d{8})(?!\d)", csv_path.stem)
        if match:
            return match.group(1)
        digits = re.sub(r"\D", "", csv_path.stem)
        return digits if len(digits) == 8 else None

    def copy_manifest_from_delivery(self, sheet_list, cached_manifests=None):
        """Find each selected sheet's local manifest or copy it from delivery."""
        cached_manifests = cached_manifests or {}
        manifests = []
        for filename in sheet_list:
            sheet = self.dir_path / filename
            date = self._batch_date(sheet)
            if not date:
                raise InvalidFilenameError(f"No batch date in {sheet}")
            batch = f"CP1_{date}_BATCH_0001"
            name = f"{batch}.csv"
            destination = sheet.parent / name
            root_copy = self.dir_path / name
            matches = cached_manifests.get(name.lower(), [])
            if destination.is_file():
                manifests.append(destination)
            elif root_copy.is_file():
                manifests.append(root_copy)
            elif len(matches) == 1:
                manifests.append(matches[0])
            elif matches:
                raise InvalidFilenameError(f"Multiple local manifests for {batch}: {matches}")
            else:
                source = Path(self.path_prefix) / batch / name
                try:
                    # Publish only a complete copy if the delivery mount goes offline.
                    with tempfile.TemporaryDirectory(dir=sheet.parent) as staging:
                        temporary = Path(staging) / "manifest.tmp"
                        shutil.copy(source, temporary)
                        temporary.replace(destination)
                except OSError as exc:
                    raise InvalidFilenameError(f"Cannot copy {source} to {destination}: {exc}") from exc
                manifests.append(destination)
        return manifests

    def file_present(self):
        """Pair SHEET and COVER files by date and load only their manifests."""
        target = self.input_path
        selected_date = None
        scan_dir = target
        if target.is_file():
            selected_date = self._batch_date(target)
            if target.suffix.lower() != ".csv" or "sheet" not in target.stem.lower() or not selected_date:
                raise InvalidFilenameError(f"Expected a dated SHEET CSV, for example 20250919_SHEET.csv: {target}")
            scan_dir = self.dir_path

        batches = {}
        cached_manifests = {}
        for entry in sorted(scan_dir.rglob("*")):
            if entry.suffix.lower() != ".csv" or not entry.is_file():
                continue
            name = entry.name.lower()
            if "sheet" in name:
                role = "sheet"
            elif "cover" in name:
                role = "cover"
            elif name.startswith("cp1_") and "_batch_" in name:
                cached_manifests.setdefault(name, []).append(entry)
                continue
            else:
                continue
            date = self._batch_date(entry)
            if selected_date and (date != selected_date or (role == "sheet" and entry != target)):
                continue
            if not date:
                raise InvalidFilenameError(f"No batch date in {entry}")
            batches.setdefault(date, {"sheet": [], "cover": []})[role].append(entry)

        if not batches:
            raise InvalidFilenameError(f"No dated SHEET/COVER CSVs found in {scan_dir}")

        self.sheet_list, self.cover_list = [], []
        for date, files in sorted(batches.items()):
            sheets, covers = files["sheet"], files["cover"]
            if selected_date:
                # Prefer a COVER beside the explicitly selected sheet.
                covers = [p for p in covers if p.parent == target.parent] or covers
            if len(sheets) != 1 or len(covers) != 1:
                raise InvalidFilenameError(
                    f"Expected one SHEET and one COVER for {date} in {scan_dir}. "
                    f"Found {len(sheets)} SHEET and {len(covers)} COVER: {sheets + covers}"
                )
            self.sheet_list.append(sheets[0])
            self.cover_list.append(covers[0])

        self.manifest_list = self.copy_manifest_from_delivery(self.sheet_list, cached_manifests)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger.info("Selected Picturae batch date(s): %s", ", ".join(sorted(batches)))

    def csv_read_path(self, csv_level: str):
        """Reads in CSV data for given level and date.
        Args:
            csv_level (str): "COVER" or "SHEET" indicating the level of data.
        """
        dataframes = []

        if csv_level == "COVER":
            data_list = self.cover_list
        elif csv_level == "SHEET":
            data_list = self.sheet_list
        elif csv_level == "MANIFEST":
            data_list = self.manifest_list
        else:
            raise ValueError("Invalid csv_level value. It must be 'COVER' or 'SHEET'. or 'MANIFEST'")

        for csv_path in data_list:
            if csv_level == "MANIFEST":
                df = pd.read_csv(csv_path, header=None, names=self.manifest_cols, dtype=str, keep_default_na=False)
                df = df[["SPECIMEN-BARCODE", "FOLDER-BARCODE"]]
            else:
                df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
                if " " in str(df.columns[0]):
                    df = standardize_headers(df)
                if csv_level == "SHEET":
                    df["IMAGE-FILENAME"] = (
                        df["IMAGE-FILENAME"]
                        .astype(str)
                        .str.replace(r"\.jpg$", "", regex=True)  # only at end
                    )
                    df.rename(columns={"IMAGE-FILENAME": "SPECIMEN-BARCODE"}, inplace=True)
                if csv_level == "COVER":
                    df["IMAGE-FILENAME"] = (
                        df["IMAGE-FILENAME"]
                        .astype(str)
                        .str.replace(r"\.jpg$", "", regex=True)  # only at end
                    )
                    df.rename(columns={"IMAGE-FILENAME": "FOLDER-BARCODE"}, inplace=True)

            dataframes.append(df)

        combined_csv = pd.concat(dataframes, ignore_index=True)

        if len(combined_csv) > 0:
            return combined_csv
        else:
            raise ValueError("The resulting DataFrame is empty; no data was loaded.")

    def csv_merge_and_clean(self):
        """csv_merge_and_clean:
                reads, merges and data wrangles the set of folder and specimen csvs
        """
        fold_csv, spec_csv, manifest_csv = self.read_folder_and_specimen_csvs()

        self.merge_folder_and_specimen_csvs(fold_csv, spec_csv, manifest_csv)

        self.fill_duplicate_barcodes()

        self.remove_duplicate_barcodes()

    def read_folder_and_specimen_csvs(self):
        """read the folder and specimen CSVs into the environment.
            args:
                none
        """
        fold_csv = self.csv_read_path(csv_level="COVER")
        spec_csv = self.csv_read_path(csv_level="SHEET")
        manifest_csv = self.csv_read_path(csv_level="MANIFEST")

        fold_csv.drop(columns=["DDD-BATCH-NAME", "PICTURAE-BATCH-NAME"], inplace=True)

        manifest_csv = manifest_csv[~manifest_csv["SPECIMEN-BARCODE"].astype(str).str.contains("Cover", na=False)]

        return fold_csv, spec_csv, manifest_csv

    def fill_duplicate_barcodes(self):

        # 7-9 digit
        barcode_pat = r"(?<!\d)\d{7,9}(?!\d)"

        # Only treat as "duplicate" if NOTES contains a barcode-like number
        is_duplicate = self.record_full["sheet_notes"].astype(str).str.contains(barcode_pat, regex=True, na=False)

        self.record_full["DUPLICATE"] = is_duplicate
        self.record_full["PARENT-BARCODE"] = ""

        # Determine if original barcode followed the underscore suffix protocol
        orig_bar = self.record_full["SPECIMEN-BARCODE"].astype(str)
        had_underscore_suffix = orig_bar.str.contains(r"_\d+$", regex=True, na=False)

        self.record_full["SPECIMEN-BARCODE"] = self.record_full["SPECIMEN-BARCODE"].apply(remove_barcode_suffix)

        # Set parent barcode for duplicates
        self.record_full.loc[is_duplicate, "PARENT-BARCODE"] = self.record_full.loc[is_duplicate, "SPECIMEN-BARCODE"]

        notes_dup = self.record_full.loc[is_duplicate, "sheet_notes"].astype(str)
        candidates = notes_dup.apply(lambda s: extract_barcodes_from_notes(s, min_len=7))

        # Only overwrite when protocol was used AND notes has exactly one plausible barcode
        overwrite_mask = is_duplicate & had_underscore_suffix
        overwrite_idx = self.record_full.index[overwrite_mask]

        # Keep only those with exactly one candidate
        one_candidate = candidates.apply(len).eq(1)
        overwrite_idx = overwrite_idx.intersection(one_candidate[one_candidate].index)

        self.record_full.loc[overwrite_idx, "SPECIMEN-BARCODE"] = candidates.loc[overwrite_idx].apply(lambda xs: xs[0]).values

        self.record_full = fill_missing_folder_barcodes(
            df=self.record_full,
            spec_bar="SPECIMEN-BARCODE",
            fold_bar="FOLDER-BARCODE",
            parent_bar="PARENT-BARCODE",
        )

        self.record_full = self.update_duplicate_notes(spec_csv=self.record_full)

    def update_duplicate_notes(self, spec_csv):
        """Creates grouped list of barcodes that share the same parent barcode and applies to the notes section"""
        # Group by parent barcode
        grouped = spec_csv.groupby('PARENT-BARCODE')['SPECIMEN-BARCODE'].apply(list).reset_index()
        grouped.columns = ['PARENT-BARCODE', 'SPECIMEN-BARCODES']

        # Create a dictionary mapping parent barcodes to specimen barcodes
        barcode_dict = dict(zip(grouped['PARENT-BARCODE'], grouped['SPECIMEN-BARCODES']))

        # Apply the parse function to update the 'NOTES' column
        spec_csv = self.parse_duplicate_notes(spec_csv=spec_csv, barcode_dict=barcode_dict)

        return spec_csv

    def parse_duplicate_notes(self, spec_csv, barcode_dict):
        """Parses a new aggregate duplicate note for barcodes that share the same parent barcode."""

        self.logger.info("%s", barcode_dict)

        for parent_barcode, specimen_barcodes in barcode_dict.items():
            if not parent_barcode:
                continue

            # Remove repeated barcodes while preserving their order.
            common_list = list(dict.fromkeys([parent_barcode, *specimen_barcodes]))

            if len(common_list) < 2:
                continue

            for barcode in common_list:
                other_barcodes = [
                    b for b in common_list if b != barcode
                ]

                note_message = f"Multi-mount of {len(common_list)} barcodes. See also [{', '.join(other_barcodes)}]."

                spec_csv.loc[spec_csv["SPECIMEN-BARCODE"] == barcode, "sheet_notes"] = note_message

        return spec_csv

    def merge_folder_and_specimen_csvs(self, fold_csv, spec_csv, manifest_csv):
        """define self.record_full, Merge the folder and specimen CSVs and fill missing values.
            args:
                fold_csv: the folder level csv
                spec_csv: the specimen level csv
        """

        spec_csv = spec_csv.copy()
        manifest_csv = manifest_csv.copy()

        # Temporary merge keys that remove _1, _2, etc. for matching only
        spec_csv["_SPECIMEN_BARCODE_MERGE"] = spec_csv["SPECIMEN-BARCODE"].apply(remove_barcode_suffix)
        manifest_csv["_SPECIMEN_BARCODE_MERGE"] = manifest_csv["SPECIMEN-BARCODE"].apply(remove_barcode_suffix)

        matched_csv = pd.merge(
            spec_csv,
            manifest_csv.drop(columns=["SPECIMEN-BARCODE"], errors="ignore"),
            on="_SPECIMEN_BARCODE_MERGE",
            how="inner",
        )

        matched_csv.drop(columns=["_SPECIMEN_BARCODE_MERGE"], inplace=True)

        self.record_full = pd.merge(fold_csv, matched_csv, on="FOLDER-BARCODE")

        self.record_full.fillna(np.nan, inplace=True)
        self.record_full.rename(columns={
            "NOTES_x": "cover_notes",
            "NOTES_y": "sheet_notes"
        }, inplace=True)

        # Compare using suffix-less barcodes
        spec_keys = set(spec_csv["_SPECIMEN_BARCODE_MERGE"])
        matched_keys = set(
            self.record_full["SPECIMEN-BARCODE"].apply(remove_barcode_suffix)
        )

        spec_difference_keys = spec_keys - matched_keys

        if spec_difference_keys:

            filtered = spec_csv[
                spec_csv["_SPECIMEN_BARCODE_MERGE"].isin(spec_difference_keys)
            ]

            # --- Build mapping: CSV-BATCH → List of unmatched barcodes ---
            batch_map = (
                filtered.groupby("PICTURAE-BATCH-NAME")["SPECIMEN-BARCODE"]
                .apply(list)
                .to_dict()
            )

            # Optionally sort the barcode lists
            for k in batch_map:
                batch_map[k] = sorted(
                    batch_map[k],
                    key=lambda x: int(remove_barcode_suffix(str(x)))
                    if remove_barcode_suffix(str(x)).isdigit()
                    else float("inf")
                )

            raise ValueError({"unmatched_barcodes": batch_map})

        fold_difference = set(self.record_full["FOLDER-BARCODE"]) - set(manifest_csv["FOLDER-BARCODE"])

        if fold_difference:
            self.logger.warning(
                f"Following folder barcodes not in specimen csv {fold_difference}"
            )

        # Cleanup temporary columns
        spec_csv.drop(columns=["_SPECIMEN_BARCODE_MERGE"], inplace=True, errors="ignore")
        manifest_csv.drop(columns=["_SPECIMEN_BARCODE_MERGE"], inplace=True, errors="ignore")



    def remove_duplicate_barcodes(self):
        """Removing and saving rows with improperly marked duplicate records for further visual QC"""

        merge_len = len(self.record_full)

        # checking for improperly marked duplicates where specimen barcode is doubled instead of replaced
        duplicates = self.record_full[self.record_full.duplicated(subset='SPECIMEN-BARCODE', keep=False)]

        # where specimen barcode is duplicated, but collector-number is NOT duplicated.
        unmarked_dupes = duplicates[
            duplicates.duplicated(subset=['SPECIMEN-BARCODE', 'COLLECTOR-NUMBER'], keep=False) == False]

        unmarked_all = self.record_full[
            self.record_full['SPECIMEN-BARCODE'].isin(unmarked_dupes['SPECIMEN-BARCODE'])]

        # checking for duplicate rows
        self.record_full = self.record_full.drop(unmarked_dupes.index)
        self.record_full = self.record_full.drop_duplicates()

        # getting range of csv dates and writing unmarked duplicates to csv
        batch_date_list = self.record_full['PICTURAE-BATCH-NAME'].apply(extract_digits, args=(8,))

        # re-assigning date_use to a range of dates
        self.date_range = f"{batch_date_list.min()}_{batch_date_list.max()}"

        if len(unmarked_all) > 0:
            unmarked_all.to_csv(self.output_dir / f"spec_dup_{self.date_range}.csv",
                                quoting=csv.QUOTE_NONNUMERIC, index=False)

        unique_len = len(self.record_full)

        if merge_len > unique_len:
            self.logger.error(f"Detected {merge_len - unique_len} duplicate records")

    def csv_colnames(self):
        """csv_colnames: function to be used to rename columns to DB standards.
           args:
                none"""

        col_dict = {
            'PICTURAE-BATCH-NAME': 'CSV_batch',
            'FOLDER-BARCODE': 'folder_barcode',
            'SPECIMEN-BARCODE': 'CatalogNumber',
            'ACCESSION-NUMBER-(CAS)(DS)': 'herb_code',
            'ACCESSION-NUMBER': 'accession_number',
            'PARENT-BARCODE': 'parent_CatalogNumber',
            'TAXON_ID': 'taxon_id',
            'FAMILY': 'Family',
            'GENUS': 'Genus',
            'SPECIES': 'Species',
            'QUALIFIER': 'qualifier',
            'RANK-1': 'Rank 1',
            'EPITHET-1': 'Epithet 1',
            'RANK-2': 'Rank 2',
            'EPITHET-2': 'Epithet 2',
            'cover_notes': 'cover_notes',
            'HYBRID': 'Hybrid',
            'AUTHOR': 'Author',
            'COLLECTOR-NUMBER': 'collector_number',
            'COLLECTOR-ID-(1)': 'agent_id1',
            'COLLECTOR-FIRST-NAME-(1)': 'collector_first_name1',
            'COLLECTOR-MIDDLE-NAME-(1)': 'collector_middle_name1',
            'COLLECTOR-LAST-NAME-(1)': 'collector_last_name1',
            'COLLECTOR-ID-(2)': 'agent_id2',
            'COLLECTOR-FIRST-NAME-(2)': 'collector_first_name2',
            'COLLECTOR-MIDDLE-NAME-(2)': 'collector_middle_name2',
            'COLLECTOR-LAST-NAME-(2)': 'collector_last_name2',
            'COLLECTOR-ID-(3)': 'agent_id3',
            'COLLECTOR-FIRST-NAME-(3)': 'collector_first_name3',
            'COLLECTOR-MIDDLE-NAME-(3)': 'collector_middle_name3',
            'COLLECTOR-LAST-NAME-(3)': 'collector_last_name3',
            'COLLECTOR-ID-(4)': 'agent_id4',
            'COLLECTOR-FIRST-NAME-(4)': 'collector_first_name4',
            'COLLECTOR-MIDDLE-NAME-(4)': 'collector_middle_name4',
            'COLLECTOR-LAST-NAME-(4)': 'collector_last_name4',
            'COLLECTOR-ID-(5)': 'agent_id5',
            'COLLECTOR-FIRST-NAME-(5)': 'collector_first_name5',
            'COLLECTOR-MIDDLE-NAME-(5)': 'collector_middle_name5',
            'COLLECTOR-LAST-NAME-(5)': 'collector_last_name5',
            'COLLECTOR-ID-(6)': 'agent_id6',
            'COLLECTOR-FIRST-NAME-(6)': 'collector_first_name6',
            'COLLECTOR-MIDDLE-NAME-(6)': 'collector_middle_name6',
            'COLLECTOR-LAST-NAME-(6)': 'collector_last_name6',
            'LOCALITY-ID': 'locality_id',
            'COUNTRY': 'Country',
            'STATE': 'State',
            'COUNTY': 'County',
            'PRECISE_LOCALITY': 'locality',
            'LATITUDE': 'latitude',
            'LONGITUDE': 'longitude',
            'DATUM': 'datum',
            'COORDINATE-FORMAT-(DMS)-(DM)-(DD)-(UNKNOWN)': 'coordinate_format',
            'NORTHING': 'northing',
            'EASTING': 'easting',
            'ZONE': 'zone',
            'MINIMUM-ELEVATION': 'min_elevation',
            'MAXIMUM-ELEVATION': 'max_elevation',
            'ELEVATION-UNITS-(FT-OR-M)': 'elevation_unit',
            'SPECIMEN-DESCRIPTION': 'specimen_desc',
            'HABITAT-+-ASSOCIATED-SPECIES': 'habitat',
            'VERBATIM-DATE': 'verbatim_date',
            'START-DATE-MONTH-(MM)': 'start_date_month',
            'START-DATE-DAY-(DD)-': 'start_date_day',
            'START-DATE-YEAR-(YYYY)': 'start_date_year',
            'END-DATE-MONTH-(MM)': 'end_date_month',
            'END-DATE-DAY-(DD)-': 'end_date_day',
            'END-DATE-YEAR-(YYYY)': 'end_date_year',
            'DUPLICATE': 'duplicate',
            'sheet_notes': 'sheet_notes',
        }

        col_order_list = list(col_dict)

        self.record_full = self.record_full.reindex(columns=col_order_list)

        # comment out before committing, code to create simple manifests
        # self.record_full['PATH-JPG'] = self.record_full['PATH-JPG'].apply(os.path.basename)
        #
        self.record_full.rename(columns=col_dict, inplace=True)

        parent_barcode = self.record_full["parent_CatalogNumber"].astype("string").str.strip()
        catalog_barcode = self.record_full["CatalogNumber"].astype("string").str.strip()

        image_barcode = parent_barcode.where(
            parent_barcode.notna() & (parent_barcode != ""),
            catalog_barcode
        )

        # creating image path
        self.record_full["image_path"] = (
            self.record_full["CSV_batch"].astype(str).str.strip()
            + os.sep + "undatabased" + os.sep
            + image_barcode
            + ".tif"
        )

        # self.logger.info("merged csv written")

    def fill_in_century(self):
        """Fill 2-digit start_date_year values using collector history and flag unclear centuries."""

        if "unclear_century" not in self.record_full.columns:
            self.record_full["unclear_century"] = False

        collector_cache = {}

        year_mask = ~self.record_full["start_date_year"].astype(str).str.strip().str.len().isin([0, 4])

        for idx, row in self.record_full.loc[year_mask].iterrows():
            raw_year = row.get("start_date_year", "")
            raw_year = "" if pd.isna(raw_year) else str(raw_year).strip()

            if len(raw_year) == 1 and raw_year.isdigit():
                raw_year = raw_year.zfill(2)
                self.record_full.loc[idx, "start_date_year"] = raw_year

            self.record_full.loc[idx, "unclear_century"] = False

            if raw_year == "" or not raw_year.isdigit():
                continue

            if len(raw_year) != 2:
                self.record_full.loc[idx, "unclear_century"] = True
                continue

            first = row.get("collector_first_name1", "")
            last = row.get("collector_last_name1", "")
            middle = row.get("collector_middle_name1", "")

            first = "" if pd.isna(first) else str(first).strip()
            last = "" if pd.isna(last) else str(last).strip()
            middle = "" if pd.isna(middle) else str(middle).strip()

            first_name, title_first = assign_collector_titles(
                first_last='first',
                name=first,
                config=self.picturae_config
            )

            last_name, title_last = assign_collector_titles(
                first_last='last',
                name=last,
                config=self.picturae_config
            )

            title = title_first if pd.notna(title_first) and str(title_first).strip() != "" else title_last

            first_name = "" if pd.isna(first_name) else str(first_name).strip()
            last_name = "" if pd.isna(last_name) else str(last_name).strip()
            title = "" if pd.isna(title) else str(title).strip()

            if first_name == "" and last_name == "":
                self.record_full.loc[idx, "unclear_century"] = True
                continue

            cache_key = (
                first_name or None,
                last_name or None,
                middle or None,
                title or None,
            )

            if cache_key not in collector_cache:
                collector_cache[cache_key] = self.sql_csv_tools.get_agent_collecting_range(
                    first_name=first_name or None,
                    last_name=last_name or None,
                    middle_initial=middle or None,
                    title=title or None
                )

            max_year, min_year, median_year = collector_cache[cache_key]

            if max_year is None and min_year is None and median_year is None:
                self.record_full.loc[idx, "unclear_century"] = True
                continue

            centuries = {
                str(int(year)).zfill(4)[:2]
                for year in (min_year, max_year, median_year)
                if pd.notna(year)
            }

            if len(centuries) == 1:
                century_prefix = next(iter(centuries))
                self.record_full.loc[idx, "start_date_year"] = f"{century_prefix}{raw_year}"
                self.record_full.loc[idx, "unclear_century"] = False
            else:
                self.record_full.loc[idx, "unclear_century"] = True

    def missing_data_masks(self):
        """missing_data_masks: create masks and filtered csvs for each kind of relevant missing data to flag.
            returns:
                four filtered csvs --> missing_rank_csv, missing_geography_csv, missing_label_csv, invalid_date_csv
        """
        # flags in missing rank columns when > 1 infra-specific rank.
        rank1_missing = (self.record_full['Rank 1'].isna() | (self.record_full['Rank 1'] == '')) & \
                        (self.record_full['Epithet 1'].notna() & (self.record_full['Epithet 1'] != ''))

        rank2_missing = (self.record_full['Rank 2'].isna() | (self.record_full['Rank 2'] == '')) & \
                        (self.record_full['Epithet 2'].notna() & (self.record_full['Epithet 2'] != ''))

        missing_rank_csv = self.record_full.loc[rank1_missing & rank2_missing]

        # flags missing family in column
        missing_family = (self.record_full['Family'].isna() | (self.record_full['Family'] == ''))

        missing_family_csv = self.record_full.loc[missing_family]

        # flags if missing higher geography
        missing_geography = (self.record_full['Country'].isna() | (self.record_full['Country'] == '') |
                             (self.record_full['Country'].isnull()) | (self.record_full['Country'] == 'X'))

        missing_geography_csv = self.record_full.loc[missing_geography]

        # flags if label is covered or folded.
        missing_label = ["covered" in str(row).lower() or "folded" in str(row).lower()
                         for row in self.record_full['sheet_notes']]

        missing_label_csv = self.record_full.loc[missing_label]

        # flags incorrect start date and end date
        for col in ["start_date", "end_date"]:
            self.record_full[col] = self.record_full[col].apply(correct_date)

        invalid_date_mask = (~self.record_full["start_date"].apply(is_valid_date) |
                             ~self.record_full["end_date"].apply(is_valid_date))

        invalid_date_csv = self.record_full.loc[invalid_date_mask]

        # flags verbatim date too long greater than 50 char and stores them in new label_data column

        invalid_verbatim_mask = (self.record_full["verbatim_date"].fillna("").astype(str).str.len() > 50)

        # adding lable data and new genus boolean
        if "label_data" not in self.record_full.columns:
            self.record_full["label_data"] = ""

        if "new_genus" not in self.record_full.columns:
            self.record_full["new_genus"] = False

        self.save_long_verbatim_dates(invalid_verbatim_mask)

        self.restore_long_verbatim_to_label_data()

        invalid_verbatim_csv = self.record_full.loc[invalid_verbatim_mask]

        return (missing_rank_csv, missing_family_csv, missing_geography_csv, missing_label_csv, invalid_date_csv,
                invalid_verbatim_csv)

    def backfill_tax_family(self):
        """
        Fill missing Family values in two passes:
        1. from other rows in the current dataframe with the same Genus
        2. from the taxon DB using the genus -> parent family lookup

        This helps reduce missing_family flags when cover CSV rows are missing
        Family but another row in the same import already has it filled.
        """

        fam = self.record_full.get("Family")
        gen = self.record_full.get("Genus")

        if fam is None or gen is None:
            self.logger.warning("backfill_tax_family: missing Family or Genus column; skipping.")
            return

        family_clean = fam.astype(str).str.strip()
        genus_clean = gen.fillna("").astype(str).str.strip()

        fam_missing = fam.isna() | family_clean.eq("")
        genus_present = genus_clean.ne("")

        if not (fam_missing & genus_present).any():
            return

        # -----------------------------
        # Pass 1: fill from local rows
        # -----------------------------
        local_genus_family = (
            self.record_full.loc[genus_present & ~fam_missing, ["Genus", "Family"]]
            .assign(
                Genus=lambda d: d["Genus"].astype(str).str.strip(),
                Family=lambda d: d["Family"].astype(str).str.strip()
            )
        )

        # Keep only non-empty genus/family pairs
        local_genus_family = local_genus_family[
            local_genus_family["Genus"].ne("") & local_genus_family["Family"].ne("")
            ]

        # Only use genera that map to exactly one family in the current data
        genus_nunique = local_genus_family.groupby("Genus")["Family"].nunique()
        unambiguous_genera = genus_nunique[genus_nunique == 1].index

        genus_to_family_local = (
            local_genus_family[local_genus_family["Genus"].isin(unambiguous_genera)]
            .drop_duplicates(subset=["Genus"])
            .set_index("Genus")["Family"]
            .to_dict()
        )

        local_fill_mask = fam_missing & genus_present
        local_fill_series = genus_clean.map(genus_to_family_local)
        can_fill_local = local_fill_series.notna() & local_fill_series.astype(str).str.strip().ne("")

        self.record_full.loc[local_fill_mask & can_fill_local, "Family"] = local_fill_series.loc[can_fill_local]

        # Recompute masks after local fill
        fam = self.record_full.get("Family")
        family_clean = fam.astype(str).str.strip()
        fam_missing = fam.isna() | family_clean.eq("")
        mask = fam_missing & genus_present

        if not mask.any():
            return

        # -----------------------------
        # Pass 2: fill from DB
        # -----------------------------
        genus_to_family_db = {}

        unique_genera = (
            self.record_full.loc[mask, "Genus"]
            .astype(str).str.strip()
            .drop_duplicates()
            .tolist()
        )

        for genus_name in unique_genera:
            sql_genus = f"""
                SELECT ParentID
                FROM taxon
                WHERE FullName = {repr(genus_name)}
                LIMIT 1;
            """
            parent_id = self.specify_db_connection.get_one_record(sql_genus)

            if not parent_id or parent_id in (None, "", 0):
                genus_to_family_db[genus_name] = None
                continue

            sql_parent = f"""
                SELECT FullName
                FROM taxon
                WHERE TaxonID = {int(parent_id)}
                LIMIT 1;
            """
            parent_family = self.specify_db_connection.get_one_record(sql_parent)
            genus_to_family_db[genus_name] = parent_family if parent_family else None

        db_fill_series = (
            self.record_full.loc[mask, "Genus"]
            .astype(str).str.strip()
            .map(genus_to_family_db)
        )

        can_fill_db = db_fill_series.notna() & db_fill_series.astype(str).str.strip().ne("")
        self.record_full.loc[mask & can_fill_db, "Family"] = db_fill_series.loc[can_fill_db]

    def flag_missing_data(self):

        missing_rank_csv, missing_family_csv, missing_geography_csv, \
            missing_label_csv, invalid_date_csv, invalid_verbatim_csv = self.missing_data_masks()

        data_flag_dict = {
            "missing_rank": missing_rank_csv,
            "missing_family": missing_family_csv,
            "missing_geography": missing_geography_csv,
            "missing_label": missing_label_csv,
            "invalid_date": invalid_date_csv,
            "invalid_verbatim": invalid_verbatim_csv,
        }

        message_dict = {
            "missing_rank": "Taxonomic names with 2 missing ranks at covers:",
            "missing_family": "Rows missing taxonomic family at barcodes:",
            "missing_geography": "Rows missing higher geography at barcodes:",
            "missing_label": "Label covered or folded at barcodes:",
            "invalid_date": "Invalid dates at:",
            "invalid_verbatim": "Verbatim date too long at:",
        }

        message_parts = []

        for key, csv_data in data_flag_dict.items():

            if key == "missing_family" and self.family_ignore:
                continue

            if key == "missing_label":
                continue

            if len(csv_data) == 0:
                continue

            csv_data = csv_data.sort_values(by=["CSV_batch", "CatalogNumber"])

            id_col = "folder_barcode" if key in ["missing_rank", "missing_family"] else "CatalogNumber"

            # Special formatting only for invalid verbatim dates
            if key == "invalid_verbatim":

                batch_to_items = (
                    csv_data.groupby("CSV_batch")
                    .apply(
                        lambda df: [
                            f"{str(barcode).strip()}: {str(verbatim).strip()}"
                            for barcode, verbatim in zip(
                                df["CatalogNumber"],
                                df["verbatim_date"]
                            )
                        ]
                    )
                    .to_dict()
                )

                formatted_batches = "\n".join(
                    f"  {batch}:\n    " + "\n    ".join(items)
                    for batch, items in batch_to_items.items()
                )

            else:

                batch_to_items = (
                    csv_data.groupby("CSV_batch")[id_col]
                    .apply(lambda s: sorted(set(s.dropna().astype(str))))
                    .to_dict()
                )

                formatted_batches = "\n".join(
                    f"  {batch}: {items}"
                    for batch, items in batch_to_items.items()
                )

            if key == "missing_label":
                self.logger.warning(
                    f"{message_dict[key]}\n{formatted_batches}"
                )
                continue

            message_parts.append(
                f"{message_dict[key]}\n{formatted_batches}"
            )

        if message_parts:
            raise ValueError("\n\n".join(message_parts))


    def save_long_verbatim_dates(self, invalid_verbatim_mask):
        """
        Persist the original long verbatim dates before the user fixes
        them in the source CSVs.

        Existing saved values are preserved so that rerunning after
        source correction does not lose the original text.
        """
        overflow_path = os.path.join(
            self.dir_path,
            "verbatim_date_overflow.csv"
        )

        overflow = self.record_full.loc[
            invalid_verbatim_mask,
            ["CSV_batch", "CatalogNumber", "verbatim_date"]
        ].copy()

        if overflow.empty:
            return

        overflow.rename(
            columns={"verbatim_date": "original_verbatim_date"},
            inplace=True
        )

        # Normalize keys
        overflow["CSV_batch"] = overflow["CSV_batch"].astype(str).str.strip()
        overflow["CatalogNumber"] = overflow["CatalogNumber"].astype(str).str.strip()

        if os.path.isfile(overflow_path):
            existing = pd.read_csv(
                overflow_path,
                dtype=str,
                keep_default_na=False
            )

            overflow = pd.concat(
                [existing, overflow],
                ignore_index=True
            )

            # IMPORTANT:
            # keep="first" means once an original long value has been
            # captured, a later run cannot overwrite it.
            overflow.drop_duplicates(
                subset=["CSV_batch", "CatalogNumber"],
                keep="first",
                inplace=True
            )

        overflow.to_csv(
            overflow_path,
            index=False
        )


    def restore_long_verbatim_to_label_data(self):
        """
        Populate label_data from verbatim_date_overflow.csv.

        This allows the original long verbatim date to survive after
        verbatim_date has been manually corrected in the source CSV.
        """
        overflow_path = os.path.join(
            self.dir_path,
            "verbatim_date_overflow.csv"
        )

        if "label_data" not in self.record_full.columns:
            self.record_full["label_data"] = ""

        if not os.path.isfile(overflow_path):
            return

        overflow = pd.read_csv(
            overflow_path,
            dtype=str,
            keep_default_na=False
        )

        overflow["CSV_batch"] = overflow["CSV_batch"].astype(str).str.strip()
        overflow["CatalogNumber"] = overflow["CatalogNumber"].astype(str).str.strip()

        lookup = (
            overflow
            .drop_duplicates(
                subset=["CSV_batch", "CatalogNumber"],
                keep="first"
            )
            .set_index(["CSV_batch", "CatalogNumber"])
            ["original_verbatim_date"]
            .to_dict()
        )

        def get_original(row):
            key = (
                str(row["CSV_batch"]).strip(),
                str(row["CatalogNumber"]).strip()
            )

            return lookup.get(key, "")

        saved_values = self.record_full.apply(
            get_original,
            axis=1
        )

        # Only populate rows that have a saved overflow value.
        mask = saved_values.astype(str).str.strip().ne("")

        self.record_full.loc[mask, "label_data"] = saved_values.loc[mask]


    def safe_parse_coord(
        self,
        coord_string,
        coord_type: str,
        *,
        hemisphere: str | None,
        allow_hemisphere_default: bool,
    ):
        """
        coord_type: 'lat' or 'lon'
        hemisphere: one of NorthWest/NorthEast/SouthWest/SouthEast (or None/NA)
        allow_hemisphere_default: if False, DO NOT apply hemisphere-based sign guessing.
                                  Only honor explicit N/S/E/W or +/-.
        """
        _SIGN_RE = re.compile(r"^[\s]*([+-])")

        HEMISPHERE_DEFAULTS = {
            "NorthWest": ("N", "W"),
            "NorthEast": ("N", "E"),
            "SouthWest": ("S", "W"),
            "SouthEast": ("S", "E"),
        }

        try:
            if coord_string is None:
                return math.nan

            raw = str(coord_string).strip()
            if raw == "":
                return math.nan

            val = parse_coordinate(raw, coord_type=coord_type)
            if val is None:
                return math.nan

            val = float(val)
            s = raw.upper()

            # 1) Explicit N/S/E/W always wins
            ct = coord_type.lower()
            if ct in ("lat", "latitude"):
                if "S" in s:
                    return -abs(val)
                if "N" in s:
                    return abs(val)
            elif ct in ("lon", "long", "longitude"):
                if "W" in s:
                    return -abs(val)
                if "E" in s:
                    return abs(val)
            else:
                return math.nan

            # 2) Explicit typed sign wins (or already-negative parsed value)
            m = _SIGN_RE.match(raw)
            typed_sign = m.group(1) if m else None
            if typed_sign == "-":
                return -abs(val)
            if typed_sign == "+":
                return abs(val)
            if val < 0:
                return val

            # 3) If we are NOT allowed to infer hemisphere, don't guess
            if not allow_hemisphere_default:
                return math.nan

            # 4) Apply hemisphere defaults (only for safe countries)
            lat_default, lon_default = HEMISPHERE_DEFAULTS.get(str(hemisphere), ("N", "W"))

            if ct in ("lat", "latitude"):
                return abs(val) if lat_default == "N" else -abs(val)
            else:  # lon
                return -abs(val) if lon_default == "W" else abs(val)

        except Exception:
            return math.nan

    @staticmethod
    def assign_country_hemisphere_flags(
        df: pd.DataFrame,
        country_col: str = "Country",
        hemisphere_col: str = "hemisphere",
        assignable_col: str = "assign_hemisphere",
        *,
        aliases: dict | None = None,
        add_debug_cols: bool = False,
    ) -> pd.DataFrame:
        """
        Adds:
          - hemisphere_col: NorthWest/NorthEast/SouthWest/SouthEast for non-ambiguous countries; NA otherwise
          - assignable_col: True if the country does NOT cross Equator (lat 0) AND does NOT cross Prime Meridian (lon 0)
                            False if it crosses either line or cannot be matched.

        Requires: geopandas (uses Natural Earth lowres dataset bundled with geopandas)
        """


        out = df.copy()

        s = (
            out[country_col]
            .astype("string")
            .fillna("")
            .str.strip()
        )

        # Treat these as inherently non-assignable
        is_earth = s.str.lower().isin({"earth", "world", "global"})
        out[hemisphere_col] = pd.NA
        out[assignable_col] = False

        # Load polygons
        NE_COUNTRIES_ZIP = "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"

        world = gpd.read_file(NE_COUNTRIES_ZIP)

        name_col = None
        for cand in ("ADMIN", "NAME", "name"):
            if cand in world.columns:
                name_col = cand
                break
        if name_col is None:
            raise ValueError(f"Natural Earth dataset missing a name column; got {list(world.columns)}")

        world = world[[name_col, "geometry"]].rename(columns={name_col: "name"}).copy()
        world = world.dropna(subset=["geometry"])
        world_idx = world.set_index("name")

        aliases = aliases or {}

        # Precompute for unique values for speed
        unique_countries = pd.Series(s.unique(), dtype="string").fillna("").str.strip()
        unique_countries = unique_countries[
            (unique_countries != "") & (~unique_countries.str.lower().isin({"earth", "world", "global"}))]

        hemi_map: dict[str, str | pd.NA] = {}
        assign_map: dict[str, bool] = {}
        eq_map: dict[str, bool] = {}
        pm_map: dict[str, bool] = {}
        matched_map: dict[str, bool] = {}

        for orig in unique_countries.tolist():
            name = aliases.get(orig, orig)

            matched = name in world_idx.index
            matched_map[orig] = matched

            if not matched:
                hemi_map[orig] = pd.NA
                assign_map[orig] = False
                eq_map[orig] = False
                pm_map[orig] = False
                continue

            geom = world_idx.loc[name, "geometry"]
            minx, miny, maxx, maxy = geom.bounds

            crosses_equator = (miny < 0) and (maxy > 0)
            crosses_prime = (minx < 0) and (maxx > 0)

            eq_map[orig] = crosses_equator
            pm_map[orig] = crosses_prime

            safe = not (crosses_equator or crosses_prime)
            assign_map[orig] = safe

            if not safe:
                hemi_map[orig] = pd.NA
                continue

            # Use a point guaranteed to lie inside the country
            pt = geom.representative_point()
            lon, lat = float(pt.x), float(pt.y)

            ns = "N" if lat >= 0 else "S"
            ew = "E" if lon >= 0 else "W"

            hemi_map[orig] = {
                ("N", "W"): "NorthWest",
                ("N", "E"): "NorthEast",
                ("S", "W"): "SouthWest",
                ("S", "E"): "SouthEast",
            }[(ns, ew)]

        # Apply results
        out[assignable_col] = (~is_earth) & s.map(assign_map).eq(True)
        out[hemisphere_col] = s.map(hemi_map).where(out[assignable_col], pd.NA)

        if add_debug_cols:
            out["country_matched"] = ((~is_earth) & s.map(matched_map).eq(True))

            out["crosses_equator"] = ((~is_earth) & s.map(eq_map).eq(True))

            out["crosses_prime_meridian"] = ((~is_earth) & s.map(pm_map).eq(True))

        return out

    def process_lat_long_frame(self):
        """
        Creates:
          - hemisphere (NorthWest/NorthEast/SouthWest/SouthEast or NA)
          - assign_hemisphere (bool)
          - latitude_numeric
          - longitude_numeric
        Uses latitude/longitude columns
        """

        lat_col = "latitude"
        lon_col = "longitude"

        if lat_col not in self.record_full.columns and lon_col not in self.record_full.columns:
            return None  # nothing to do

        # Ensure hemisphere + assign_hemisphere exist (Country-based)
        if (
                "Country" in self.record_full.columns
                and (
                "hemisphere" not in self.record_full.columns or "assign_hemisphere" not in self.record_full.columns)
        ):
            hemi_df = self.assign_country_hemisphere_flags(
                self.record_full[["Country"]].copy(),
                country_col="Country",
                hemisphere_col="hemisphere",
                assignable_col="assign_hemisphere",
                aliases={"United States": "United States of America"},
                add_debug_cols=False,
            )
            self.record_full["hemisphere"] = hemi_df["hemisphere"]
            self.record_full["assign_hemisphere"] = hemi_df["assign_hemisphere"]

        # Create numeric columns using the row's hemisphere + assignability
        if lat_col in self.record_full.columns:
            self.record_full["latitude_numeric"] = self.record_full.apply(
                lambda row: self.safe_parse_coord(
                    row.get(lat_col),
                    coord_type="latitude",
                    hemisphere=row.get("hemisphere", None),
                    allow_hemisphere_default=bool(row.get("assign_hemisphere", False)),
                ),
                axis=1,
            )

        if lon_col in self.record_full.columns:
            self.record_full["longitude_numeric"] = self.record_full.apply(
                lambda row: self.safe_parse_coord(
                    row.get(lon_col),
                    coord_type="longitude",
                    hemisphere=row.get("hemisphere", None),
                    allow_hemisphere_default=bool(row.get("assign_hemisphere", False)),
                ),
                axis=1,
            )

        insert_after = "coordinate_format"
        new_cols = ["hemisphere", "assign_hemisphere", "latitude_numeric", "longitude_numeric"]

        # inserting columns in the right location after existing coord details
        cols = list(self.record_full.columns)
        present_new = [c for c in new_cols if c in self.record_full.columns]
        base = [c for c in cols if c not in present_new]

        i = base.index(insert_after) + 1 if insert_after in base else len(base)
        cols = base[:i] + present_new + base[i:]

        self.record_full = self.record_full.reindex(columns=cols)

        return self.record_full.copy()

    def add_gadm_coord_checks(self):
        """
        Passive coord QA check:
          - reverse-looks up GADM country/admin1 from numeric coordinates
          - sets `coord_admin_check_pass`
          - uses GadmLookup class for normalization/fuzzy matching
        """

        required_cols = ["latitude_numeric", "longitude_numeric"]
        if not all(c in self.record_full.columns for c in required_cols):
            self.logger.info("GADM coord check skipped: numeric coordinate columns not present.")
            return

        new_cols = [
            "gadm_country",
            "gadm_admin1",
            "gadm_lookup_found",
            "coord_admin_check_pass",
        ]
        for c in new_cols:
            if c not in self.record_full.columns:
                self.record_full[c] = ""

        valid_mask = (
                pd.to_numeric(self.record_full["latitude_numeric"], errors="coerce").notna()
                & pd.to_numeric(self.record_full["longitude_numeric"], errors="coerce").notna()
        )

        if not valid_mask.any():
            self.logger.info("GADM coord check skipped: no valid numeric coordinates.")
            return

        lookup = None

        try:
            lookup = GadmLookup(
                host="localhost",
                dbname="gis",
                user="postgres",
                password="postgres",
                port=self.picturae_config.GADM_PORT,
                adm1_table="public.gadm",
            )

            for idx, row in self.record_full.loc[valid_mask].iterrows():
                lat = pd.to_numeric(row.get("latitude_numeric"), errors="coerce")
                lon = pd.to_numeric(row.get("longitude_numeric"), errors="coerce")

                result = lookup.lookup_admin_div(lat=lat, lon=lon)
                if not result:
                    self.record_full.loc[idx, "gadm_lookup_found"] = False
                    self.record_full.loc[idx, "coord_admin_check_pass"] = False
                    continue

                self.record_full.loc[idx, "gadm_country"] = result.get("gadm_country", "")
                self.record_full.loc[idx, "gadm_admin1"] = result.get("gadm_admin1", "")
                self.record_full.loc[idx, "gadm_lookup_found"] = True

                passed = lookup.validate_country_admin1(
                    declared_country=row.get("Country", ""),
                    declared_state=row.get("State", ""),
                    gadm_result=result,
                    verify_region=self.verify_region
                )

                self.record_full.loc[idx, "coord_admin_check_pass"] = passed

        except Exception as e:
            raise ValueError(f"GADM coord check skipped due to DB/query error: {e}")
        finally:
            if lookup is not None:
                lookup.close()

        insert_after = "longitude_numeric"
        add_cols = ["gadm_country", "gadm_admin1", "gadm_lookup_found", "coord_admin_check_pass"]

        cols = list(self.record_full.columns)
        present_new = [c for c in add_cols if c in cols]
        base = [c for c in cols if c not in present_new]

        i = base.index(insert_after) + 1 if insert_after in base else len(base)
        self.record_full = self.record_full.reindex(columns=base[:i] + present_new + base[i:])

        found_ct = (self.record_full["gadm_lookup_found"].astype(str) == "True").sum()
        pass_ct = (self.record_full["coord_admin_check_pass"].astype(str) == "True").sum()
        fail_ct = (self.record_full["coord_admin_check_pass"].astype(str) == "False").sum()

        self.logger.info(f"GADM coord check complete: found={found_ct}, pass={pass_ct}, fail={fail_ct}")

        self.append_coord_verify_note()


    def append_coord_verify_note(self):
        """adds note for out of bounds coordinates to the sheet notes section"""
        note = "Verify lat/long coordinates or geo name."

        if "coord_admin_check_pass" not in self.record_full.columns or "sheet_notes" not in self.record_full.columns:
            return

        fail_mask = self.record_full["coord_admin_check_pass"].isin([False, "False", 0])
        existing_notes = self.record_full["sheet_notes"].fillna("").astype(str).str.strip()
        already_has_note = existing_notes.str.contains(re.escape(note), na=False)

        update_mask = fail_mask & ~already_has_note

        self.record_full.loc[update_mask, "sheet_notes"] = np.where(
            existing_notes.loc[update_mask] == "",
            note,
            existing_notes.loc[update_mask] + " " + note
        )


    def fill_missing_country(self):
        """
        Replace blank / placeholder Country values with 'Earth'.
        Treats empty strings, NA-like values, and literal 'X' as missing.
        """

        if "Country" not in self.record_full.columns:
            self.logger.warning("fill_missing_country_with_earth: Country column missing; skipping.")
            return

        country_series = self.record_full["Country"].astype(str).str.strip()

        missing_country_mask = (
                self.record_full["Country"].isna()
                | country_series.isin(["", "X", "nan", "<NA>"])
        )

        self.record_full.loc[missing_country_mask, "Country"] = "Earth"


    def taxon_concat(self, row):
        """taxon_concat:
                parses taxon columns to check taxon database, adds the Genus species, ranks, and Epithets,
                in the correct order, to create new taxon fullname in self.fullname. so that can be used for
                database checks.
            args:
                row: a row from a csv file containing taxon information with correct column names

        """
        hyb_index = self.record_full.columns.get_loc('Hybrid')
        is_hybrid = row.iloc[hyb_index]

        # defining empty strings for parsed taxon substrings
        full_name = ""
        tax_name = ""
        first_intra = ""
        gen_spec = ""
        hybrid_base = ""

        gen_index = self.record_full.columns.get_loc('Genus')
        genus = row.iloc[gen_index]

        column_sets = [
            ['Genus', 'Species', 'Rank 1', 'Epithet 1', 'Rank 2', 'Epithet 2'],
            ['Genus', 'Species', 'Rank 1', 'Epithet 1'],
            ['Genus', 'Species']
        ]

        for columns in column_sets:
            for column in columns:
                index = self.record_full.columns.get_loc(column)
                if pd.notna(row.iloc[index]) and row.iloc[index] != '':
                    if columns == column_sets[0]:
                        full_name += f" {row.iloc[index]}"
                    elif columns == column_sets[1]:
                        first_intra += f" {row.iloc[index]}"
                    elif columns == column_sets[2]:
                        gen_spec += f" {row.iloc[index]}"

        full_name = full_name.strip()
        first_intra = first_intra.strip()
        gen_spec = gen_spec.strip()
        # creating taxon name
        # creating temporary string in order to parse taxon names without qualifiers
        separate_string = remove_qualifiers(full_name)

        taxon_strings = separate_string.split()

        second_epithet_in = row.iloc[self.record_full.columns.get_loc('Epithet 2')]
        first_epithet_in = row.iloc[self.record_full.columns.get_loc('Epithet 1')]
        spec_in = row.iloc[self.record_full.columns.get_loc('Species')]
        genus_in = row.iloc[self.record_full.columns.get_loc('Genus')]
        # changing name variable based on condition

        if pd.notna(second_epithet_in) and second_epithet_in != '':
            tax_name = remove_qualifiers(second_epithet_in)
        elif pd.notna(first_epithet_in) and first_epithet_in != '':
            tax_name = remove_qualifiers(first_epithet_in)
        elif pd.notna(spec_in) and spec_in != '':
            tax_name = remove_qualifiers(spec_in)
        elif pd.notna(genus_in) and genus_in != '':
            tax_name = remove_qualifiers(genus_in)
        else:
            return ValueError('missing taxon in row')

        if is_hybrid is True:
            if first_intra == full_name:
                if "var." in full_name or "subsp." in full_name or " f." in full_name or "subf." in full_name:
                    hybrid_base = full_name
                    full_name = " ".join(taxon_strings[:2])
                elif full_name != genus and full_name == gen_spec:
                    hybrid_base = full_name
                    full_name = taxon_strings[0]
                elif full_name == genus:
                    hybrid_base = full_name
                else:
                    self.logger.error('hybrid base not found')

            elif len(first_intra) != len(full_name):
                if "var." in full_name or "subsp." in full_name or " f." in full_name or "subf." in full_name:
                    hybrid_base = full_name
                    full_name = " ".join(taxon_strings[:4])
                else:
                    pass

        return str(gen_spec), str(full_name), str(first_intra), str(tax_name), str(hybrid_base)


    def add_date_precision(self):
        """Add nullable precision codes from the original date components.

        Year only = 3, year/month = 2, and year/month/day = 1.
        Empty dates and other incomplete combinations remain null.
        """
        for prefix in ("start", "end"):
            date_col = f"{prefix}_date"
            precision_col = f"{date_col}_precision"
            has_year, has_month, has_day = [
                ~self.record_full[f"{date_col}_{part}"]
                .astype("string").str.strip().fillna("")
                .isin(["", "nan", "None", "<NA>"])
                for part in ("year", "month", "day")
            ]

            precision = pd.Series(pd.NA, index=self.record_full.index, dtype="Int64")
            precision.loc[has_year & ~has_month & ~has_day] = 3
            precision.loc[has_year & has_month & ~has_day] = 2
            precision.loc[has_year & has_month & has_day] = 1

            self.record_full.drop(columns=[precision_col], errors="ignore", inplace=True)
            self.record_full.insert(
                self.record_full.columns.get_loc(date_col) + 1,
                precision_col,
                precision,
            )

    def col_clean(self):
        """parses and cleans dataframe columns until ready for upload.
            runs dependent function taxon concat
        """
        self.fill_in_century()

        # concatenate date

        for col_name in list(["start", "end"]):
            self.record_full[f'{col_name}_date'] = self.record_full.apply(
                lambda row: format_date_columns(row[f'{col_name}_date_year'],
                                                row[f'{col_name}_date_month'], row[f'{col_name}_date_day']), axis=1)

        for colname in ['verbatim_date', 'locality', 'collector_number']:
            self.record_full[colname] = self.record_full[colname].apply(
                lambda x: replace_apostrophes(x).strip() if isinstance(x, str) else x
            )


        # filling in missing family with existing genera in DB
        self.backfill_tax_family()
        # filling in missing higher geography with placeholder
        self.fill_missing_country()
        # flagging missing data
        self.flag_missing_data()

        # self clean lat long:
        self.process_lat_long_frame()

        # detect alt utm crs

        self.record_full = apply_crs_exceptions(self.record_full)

        # reverse geocode coords against GADM and flag admin mismatches
        self.add_gadm_coord_checks()

        # converting hybrid column to true boolean
        self.record_full['Hybrid'] = self.record_full['Hybrid'].apply(str_to_bool)

        # Replace '.jpg' or '.jpeg' (case insensitive) with '.tif'
        self.record_full['image_path'] = self.record_full['image_path'].str.replace(r"\.jpe?g", ".tif",
                                                                                    case=False, regex=True)

        # truncating image_path column and concatenating with batch path
        self.record_full['CSV_batch'] = self.record_full['CSV_batch'].apply(
            lambda csv_batch: remove_before(csv_batch, "CP1"))

        self.record_full['image_path'] = self.record_full['image_path'].apply(
            lambda path_img: path.basename(path_img))

        self.record_full['image_path'] = self.path_prefix + self.record_full['CSV_batch'] + f"{os.path.sep}undatabased" + \
                                         f"{os.path.sep}" + self.record_full['image_path']

        # removing leading and trailing space from taxa
        tax_cols = ['Genus', 'Species', 'Rank 1', 'Epithet 1', 'Rank 2', 'Epithet 2']

        self.record_full[tax_cols] = self.record_full[tax_cols].map(
            lambda x: x.strip() if isinstance(x, str) else x)

        self.move_indet_species_to_sheet_notes()

        # filling in missing subtaxa ranks for first infraspecific rank
        self.record_full['missing_rank'] = (pd.isna(self.record_full[f'Rank 1']) & pd.notna(
            self.record_full[f'Epithet 1'])) | \
                                           ((self.record_full[f'Rank 1'] == '') & (self.record_full[f'Epithet 1'] != ''))

        self.record_full['missing_rank'] = self.record_full['missing_rank'].astype(bool)

        placeholder_rank = (pd.isna(self.record_full['Rank 1']) | (self.record_full['Rank 1'] == '')) & \
                           (self.record_full['missing_rank'] == True)

        # Set 'Rank 1' to 'subsp.' where the condition is True
        self.record_full.loc[placeholder_rank, 'Rank 1'] = 'subsp.'

        # parsing taxon columns
        self.record_full[['gen_spec', 'fullname',
                          'first_intra',
                          'taxname', 'hybrid_base']] = self.record_full.apply(self.taxon_concat,
                                                                              axis=1, result_type='expand')

        # setting datatypes for columns
        string_list = self.record_full.columns.to_list()

        self.record_full[string_list] = self.record_full[string_list].astype(str)

        self.record_full = self.record_full.replace(['', None, 'nan', np.nan], '')

        self.record_full = fill_empty_col(self.record_full, string_fill="[unspecified]", col_name="locality")

        self.record_full = fill_empty_col(self.record_full, string_fill="[No date on label]", col_name="verbatim_date")

        # Run after string cleanup so precision remains nullable integers.
        self.add_date_precision()

    def barcode_has_record(self):
        """check if barcode / catalog number already in collectionobject table"""
        self.record_full['CatalogNumber'] = self.record_full['CatalogNumber'].apply(remove_non_numerics)
        self.record_full['CatalogNumber'] = self.record_full['CatalogNumber'].astype(str)
        self.record_full['barcode_present'] = ''

        for index, row in self.record_full.iterrows():
            barcode = row['CatalogNumber']
            barcode = barcode.zfill(9)
            sql = f'''select CatalogNumber from collectionobject
                      where CatalogNumber = "{barcode}";'''
            self.logger.info(f"running query: {sql}")
            db_barcode = self.specify_db_connection.get_one_record(sql)
            if db_barcode is None:
                self.record_full.loc[index, 'barcode_present'] = False
            else:
                self.record_full.loc[index, 'barcode_present'] = True

    def image_has_record(self):
        """checks if image name/barcode already in image_db"""

        self.record_full['image_present_db'] = self.record_full['image_path'].apply(
            lambda filepath: self.image_client.check_image_db_if_file_imported(
                collection="Botany", filename=filepath, search_type='path', exact=True
            )
        )

    def check_barcode_match(self):
        """checks if filepath barcode matches catalog number barcode
            just in case merge between folder and specimen level data was not clean"""
        self.record_full['file_path_digits'] = self.record_full['image_path'].apply(
            lambda path: self.get_first_digits_from_filepath(path, field_size=9)
        )
        self.record_full['is_barcode_match'] = self.record_full.apply(lambda row: (row['file_path_digits'] ==
                                                                                   row['CatalogNumber'].zfill(9)) or
                                                                                  str_to_bool(row['duplicate']) is True,
                                                                      axis=1)

        self.record_full = self.record_full.drop(columns='file_path_digits')

    def check_if_images_present(self):
        """checks that each image exists, creating boolean column for later use"""

        paths = self.record_full["image_path"].fillna("").astype(str)

        dir_to_files = {}

        for directory in paths.map(os.path.dirname).drop_duplicates():
            if not directory:
                continue

            try:
                dir_to_files[directory] = set(os.listdir(directory))
            except FileNotFoundError:
                dir_to_files[directory] = set()

        basenames = paths.map(os.path.basename)
        directories = paths.map(os.path.dirname)

        exists_mask = [
            filename in dir_to_files.get(directory, set())
            for directory, filename in zip(directories, basenames)
        ]

        duplicate_mask = self.record_full["duplicate"].apply(str_to_bool)

        self.record_full["image_valid"] = pd.Series(exists_mask, index=self.record_full.index) | duplicate_mask


    def move_indet_species_to_sheet_notes(self):
        """
        If Species is indet. or undet., copy that value into sheet_notes
        and clear species, so it does not get used in taxon parsing.
        """

        species_clean = self.record_full["Species"].astype(str).str.strip()
        mask = species_clean.str.lower().isin(["indet.", "undet."])

        if not mask.any():
            return

        existing_notes = self.record_full.loc[mask, "sheet_notes"].fillna("").astype(str).str.strip()

        self.record_full.loc[mask, "sheet_notes"] = np.where(
            existing_notes == "",
            species_clean.loc[mask],
            existing_notes + " " + species_clean.loc[mask]
        )

        self.record_full.loc[mask, "Species"] = ""

    def taxon_process_row(self, row):
        """applies taxon_get to a row of the picturae python dataframe"""
        taxon_id = self.sql_csv_tools.taxon_get(
            name=row['fulltaxon'],
            hybrid=str_to_bool(row['Hybrid']),
            taxname=row['taxname']
        )
        # Check for new genus to verify family assignment
        new_genus = False
        if taxon_id is None:
            genus_id = self.sql_csv_tools.taxon_get(
                name=row['Genus'],
                hybrid=str_to_bool(row['Hybrid']),
                taxname=row['taxname']
            )
            if genus_id is None:
                new_genus = True

        return taxon_id, new_genus

    def check_taxa_against_database(self):
        """check_taxa_against_database:
                concatenates every taxonomic column together to get the full taxonomic name,
                checks full taxonomic name against database and retrieves taxon_id if present
                and `None` if absent from db. In TNRS, only taxonomic names with a `None`
                result will be checked.
                args:
                    None
        """

        col_list = ['Genus', 'Species', 'Rank 1', 'Epithet 1', 'Rank 2', 'Epithet 2']

        # Build fulltaxon
        self.record_full['fulltaxon'] = (
            self.record_full[col_list].fillna('')
            .apply(lambda x: ' '.join(x[x != '']), axis=1)
            .str.strip()
        )

        # If empty or "missing taxon", fall back to Family
        self.record_full['fulltaxon'] = self.record_full.apply(
            lambda row: row['Family'] if (not row['fulltaxon'] or 'missing taxon' in row['fulltaxon'])
            else row['fulltaxon'],
            axis=1
        )

        # take the first occurrence of Hybrid/taxname/Genus per fulltaxon

        lookup_cols = ["fulltaxon", "Hybrid", "taxname", "Genus"]

        key_df = (
            self.record_full[lookup_cols]
            .dropna(subset=["fulltaxon"])
            .drop_duplicates()
            .reset_index(drop=True)
        )

        # Apply your lookup exactly once per unique fulltaxon
        results = pd.DataFrame([self.taxon_process_row(row) for _, row in key_df.iterrows()],
                                columns=["taxon_id", "new_genus"], index=key_df.index)

        lookup = key_df.join(results).set_index(lookup_cols,verify_integrity=True)

        # Match each original row
        row_keys = pd.MultiIndex.from_frame(self.record_full[lookup_cols])

        matched = lookup.reindex(row_keys)

        # Assign in original row order.
        self.record_full["taxon_id"] = pd.array(matched["taxon_id"], dtype="Int64")

        self.record_full["new_genus"] = (matched["new_genus"].to_numpy())

        # Preserve taxon_idx as an alphabetical index of fulltaxon.
        codes, _ = pd.factorize(
            self.record_full["fulltaxon"],
            sort=True,
        )
        taxon_idx = pd.array(codes, dtype="Int64")
        taxon_idx[taxon_idx == -1] = pd.NA

        self.record_full["taxon_idx"] = taxon_idx

        self.record_full.drop(columns=["fulltaxon"], inplace=True)

    def taxon_check_tnrs(self):
        """taxon_check_real:
           Sends the concatenated taxon column, through TNRS, to match names,
           with and without spelling mistakes, only checks base name
           for hybrids as IPNI does not work well with hybrids
           """

        bar_tax = self.record_full[pd.isna(self.record_full['taxon_id']) | (self.record_full['taxon_id'] == '')]

        if len(bar_tax) <= 0:

            self.record_full['overall_score'] = 1

            self.record_full['name_matched'] = ''

            self.record_full['matched_name_author'] = ''

        elif len(bar_tax) >= 1:

            bar_tax = bar_tax[['CatalogNumber', 'fullname']]

            resolved_taxon = iterate_taxon_resolve(bar_tax)

            resolved_taxon.fillna({'overall_score': 0}, inplace=True)

            resolved_taxon = resolved_taxon.drop(columns=["fullname", "unmatched_terms"])

            # merging columns on Catalog Number
            if len(resolved_taxon) > 0:
                self.record_full = pd.merge(self.record_full, resolved_taxon, on="CatalogNumber", how="left")
            else:
                raise ValueError("resolved TNRS data not returned")

        self.cleanup_tnrs()

    def cleanup_tnrs(self):
        """cleanup_tnrs: operations to re-consolidate rows with hybrids parsed for tnrs,
            and rows with missing rank parsed for tnrs.
            Separates qualifiers into new column as well.
            note: Threshold of .99 is set so that it will flag any taxon that differs from its match in any way,
            which is why a second taxon-concat is not run.
        """

        # re-consolidating hybrid column to fullname and removing hybrid_base column

        self.record_full['hybrid_base'] = self.record_full['hybrid_base'].astype(str).str.strip()

        hybrid_mask = (self.record_full['hybrid_base'].notna()) & (self.record_full['hybrid_base'] != '')

        self.record_full.loc[hybrid_mask, 'fullname'] = self.record_full.loc[hybrid_mask, 'hybrid_base']

        self.record_full = self.record_full.drop(columns=['hybrid_base'])

        # consolidating taxonomy with replaced rank

        self.record_full['missing_rank'] = self.record_full['missing_rank'].replace({'True': True,
                                                                                     'False': False}).astype(bool)
        # mask for successful match
        good_match = (self.record_full["name_matched"].notna() & self.record_full["name_matched"].ne("")
                      & self.record_full["overall_score"].ge(0.99))

        # creating mask for missing ranks
        rank_mask = (self.record_full['missing_rank'] == True) & \
                    (self.record_full['fullname'] != self.record_full['name_matched']) & good_match

        # replacing good matches with their matched names
        self.record_full.loc[rank_mask, 'fullname'] = self.record_full.loc[rank_mask, 'name_matched']

        # replacing rank for missing rank cases in first intra and full taxon
        for col in ['fullname', 'first_intra']:
            self.record_full.loc[rank_mask, col] = \
                self.record_full.loc[rank_mask, col].str.replace(" subsp. ", " var. ",
                                                                 regex=False)

        for col in ['fullname', 'gen_spec', 'first_intra', 'taxname']:
            self.record_full[col] = self.record_full[col].apply(remove_qualifiers)

        # pulling new tax IDs for corrected missing ranks

        self.record_full.loc[rank_mask, 'taxon_id'] = self.record_full.loc[rank_mask, 'fullname'].apply(
            self.sql_csv_tools.taxon_get)

        if self.tnrs_ignore is False:
            self.flag_tnrs_rows()

    def flag_tnrs_rows(self):
        """function to flag TNRS rows that do not pass the .99 match threshold"""
        taxon_to_correct = self.record_full[(self.record_full['overall_score'] < 0.99) &
                                            (pd.notna(self.record_full['overall_score'])) &
                                            (self.record_full['overall_score'] != 0)]

        taxon_correct_table = (taxon_to_correct[['CSV_batch', 'fullname', 'name_matched', 'overall_score']]
                               .drop_duplicates().sort_values(by=['CSV_batch', 'fullname']).reset_index(drop=True))

        if not taxon_correct_table.empty:
            raise IncorrectTaxonError(
                "TNRS has rejected taxonomic names at the following batches:\n"
                + taxon_correct_table.to_string(index=False)
            )

    def read_and_merge_image_manifest(self):
        """to keep taxonomic family consistent with herbarium cabinet order,
            merges the family number from the picturae imaging manifests.
            Herbarium cabinet family number supersedes 'correct' family assignment.
        """
        batch_list = list(set(self.record_full['CSV_batch']))
        headers = ["type", "folder_barcode", "CatalogNumber", "Family", "Barcode", "Timestamp", "Path"]
        full_manifest = pd.DataFrame(columns=headers)
        local_manifests = {Path(item).stem.lower(): item for item in self.manifest_list}
        # reads and concatenates each imaging manifest from the path
        for batch in batch_list:
            path_to_csv = Path(self.path_prefix) / batch / f"{batch}.csv"
            if not path_to_csv.is_file():
                path_to_csv = local_manifests.get(batch.lower(), path_to_csv)
            batch_manifest = pd.read_csv(path_to_csv, names=headers)
            full_manifest = pd.concat([full_manifest, batch_manifest], ignore_index=True)

        full_manifest = full_manifest.loc[full_manifest['type'].str.lower() == 'folder'.lower()]
        # keeping only family and cover barcode to merge
        full_manifest.drop(columns=["type", "CatalogNumber", "Barcode", "Timestamp", "Path"], inplace=True)

        self.record_full = pd.merge(self.record_full, full_manifest, on="folder_barcode", how="left")

        # adding boolean column for rows where manifest family number differs from accepted family and neither are NA
        self.record_full['family_diff'] = np.where(
            self.record_full['Family_x'].notna() & self.record_full['Family_y'].notna() &
            self.record_full['Family_x'].str.strip().ne("") & self.record_full['Family_y'].str.strip().ne("") &
            (self.record_full['Family_x'] != self.record_full['Family_y']),
            True, False)

        self.record_full['Family_x'] = np.where(
            self.record_full['Family_y'].notna() & self.record_full['Family_y'].str.strip().ne(""),
            self.record_full['Family_y'],
            self.record_full['Family_x']
        )

        self.record_full.drop(columns="Family_y", inplace=True)

        self.record_full.rename(columns={"Family_x": "Family"}, inplace=True)

    def write_upload_csv(self):
        """write_upload_csv: writes a copy of csv to PIC upload
            allows for manual review before uploading.
        """

        self.read_and_merge_image_manifest()

        self.record_full.drop(columns=['folder_barcode', 'start_date_month',
                                       'start_date_day', 'start_date_year', 'end_date_month',
                                       'end_date_day', 'end_date_year'], inplace=True)

        file_path = self.output_dir / f"PIC_record_{self.date_range}.csv"

        # quoting non-numerics/non-bools to prevent punctuation from splitting columns
        cols_to_quote = self.record_full.select_dtypes(include=['object']).columns

        self.record_full[cols_to_quote] = self.record_full[cols_to_quote].astype(str)

        # replacing nas and literal string NA
        self.record_full = self.record_full.fillna(pd.NA).replace({"<NA>": pd.NA, "nan": pd.NA})

        self.record_full.to_csv(file_path, index=False, encoding='utf-8', quoting=csv.QUOTE_NONNUMERIC)

        self.logger.info(f'DataFrame has been saved to csv as: {file_path}')

    def run_all(self):
        """run_all: runs all methods in the class in order"""
        # setting directory
        to_current_directory()
        # verifying file presence
        self.file_present()
        # merging and cleaning csv files
        self.csv_merge_and_clean()
        # renaming columns
        self.csv_colnames()
        # cleaning data
        self.col_clean()
        # check taxa against db
        self.check_taxa_against_database()
        # running taxa through TNRS
        self.taxon_check_tnrs()
        # checking if barcode record present in database
        self.barcode_has_record()
        # checking if barcode has valid image file
        self.check_if_images_present()
        # checking if image has record
        self.image_has_record()
        # checking if barcode has valid file name for barcode
        self.check_barcode_match()
        # writing csv for inspection and upload
        self.write_upload_csv()


#
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Runs checks on Picturae csvs and returns "
                                                 "wrangled csv ready for upload")

    parser.add_argument('-v', '--verbosity',
                        help='verbosity level. repeat flag for more detail',
                        default=0,
                        dest='verbose',
                        action='count')

    parser.add_argument("-t", "--tnrs_ignore", nargs="?", required=True, help="True or False, choice to "
                                                                              "ignore TNRS' matched name "
                                                                              "for taxa that score < .99")

    parser.add_argument("-f", "--family_ignore", action="store_true", default=False,
                        help="Skip missing-family validation (checked by default)")

    parser.add_argument("-l", "--log_level", nargs="?",
                        default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
                        help="Logging level (default: %(default)s)")

    parser.add_argument("-vr", "--verify_region", nargs="?", const=True, default=True,
                        help="True checks country and region; False checks country only (default: True)")

    args = parser.parse_args()

    pic_config = get_config("Botany_PIC")

    picturae_csv_instance = CsvCreatePicturae(config=pic_config, logging_level=args.log_level,
                                             tnrs_ignore=args.tnrs_ignore, verify_region=args.verify_region,
                                             family_ignore=args.family_ignore)
