from os import path
sla = path.sep

# database credentials
SPECIFY_DATABASE_HOST = "db.institution.org"
SPECIFY_DATABASE_PORT = 3306
SPECIFY_DATABASE = "database"
USER = "redacted"
PASSWORD = "redacted"

COLLECTION_NAME = "Botany"

AGENT_ID = "your_agent_id"

IMAGE_SUFFIX = "[0-9]*([-_])*[0-9a-zA-Z]?.(JPG|jpg|jpeg|TIFF|tif)"

PREFIX = f"{sla}path{sla}to{sla}image{sla}folder"

PIC_SCAN_FOLDERS = f"CP1_YYYYMMDD_BATCH_0001{sla}"

DATA_FOLDER = f"csv_folder_name{sla}"
CSV_SPEC = f"{sla}specimen_csv_prefix"
CSV_FOLD = f"{sla}folder_csv_prefix"

# batch assembler terms
RESIZED_PREFIX = f'{sla}path{sla}to{sla}resized_images{sla}'

ASSEMBLER_DESTINATION = f'{sla}path{sla}to{sla}digileap_folder"'


# standard input directories for clean client
PROJECTS = ["LabelLlama", "picturae", "nfn"]

INPUT_DIR = "csv_clean/<name>/input"

OUTPUT_DIR = "csv_clean/<name>/output"


# title substrings to seperate from agent names
AGENT_FIRST_TITLES = []
AGENT_LAST_TITLES = []

# nfn clean config terms

NFN_BLACKLIST = ["username1", "username2", "username3"]

NFN_CSV_FOLDER = "nfn_csv"

OLLAMA_URL = "http://10.1.1.1.1:11111"

GADM_PORT = 5432

# placeholder bounding elevation (6190 highest in North America)
ELEV_UPPER_BOUND = 6190

ACCEPTED_DATUMS = ["WGS", "NAD", "OSGRB", "ETRS", "ED", "GDA", "JGD", "Tokyo", "KGD",
                   "TWD", "BJS", "XAS", "GCJ", "BD", "PZ", "GTRF", "CGCS",
                   "CGS", "ITRF", "ITRS", "SAD"]

NFN_COL_DICT = {
            'Barcode': 'Barcode',
            'Country': 'Country',
            'State': 'State',
            'County': 'County',
            'CollectorNumber': 'CollectorNumber',
            'classification_id': 'classification',
            'user_name': 'user_name',
            'user_id': 'user_id',
            'workflow_name': 'workflow_name',
            'workflow_version': 'workflow_version',
            'subject_ids': 'subject_ids',
            'Herbarium Code': 'herbarium_code',
            'Accession Number': 'AltCatalogNumber',  # accession number
            'Habitat': 'Remarks',  # Habitat
            'Plant Description': 'Text1',  # specimen description
            'Elevation - Minimum': 'MinElevation',
            'Elevation - Maximum': 'MaxElevation',
            'Elevation Units': 'OriginalElevationUnit',
            'Are there geographic coordinates present?_1': "coordinates_present_1",
            'Township_1': 'Township_1',
            'Range_1': 'Range_1',
            'Section_1': 'Section_1',
            'Map Quadrangle_1': 'Quadrangle_1',
            'UTM Zone_1': "Utm_zone_1",
            'UTM Easting_1': "Utm_easting_1",
            'UTM Northing_1': "Utm_northing_1",
            'UTM - Datum_1': "Utm_datum_1",
            'Latitude coordinates - Verbatim_1': 'lat_verbatim_1',
            'Longitude coordinates - Verbatim_1': 'long_verbatim_1',
            'Datum - Latitude, Longitude_1': 'lat_long_datum_1',
            'Is there another set of coordinates that need to be transcribed?_1': "coordinates_present_2",
            'Township_2': 'Township_2',
            'Range_2': 'Range_2',
            'Section_2': 'Section_2',
            'Map Quadrangle_2': 'Quadrangle_2',
            'UTM Zone_2': "Utm_zone_2",
            'UTM Easting_2': "Utm_easting_2",
            'UTM Northing_2': "Utm_northing_2",
            'UTM - Datum_2': "Utm_datum_2",
            'Latitude coordinates - Verbatim_2': 'lat_verbatim_2',
            'Longitude coordinates - Verbatim _2': 'long_verbatim_2',
            'Datum - Latitude, Longitude_2': 'lat_long_datum_2',
            'Is there another set of coordinates that need to be transcribed?_2': "coordinates_present_3",
            'Township_3': 'Township_3',
            'Range_3': 'Range_3',
            'Section_3': 'Section_3',
            'Map Quadrangle_3': 'Quadrangle_3',
            'UTM Zone_3': "Utm_zone_3",
            'UTM Easting_3': "Utm_easting_3",
            'UTM Northing_3': "Utm_northing_3",
            'UTM - Datum_3': "Utm_datum_3",
            'Latitude coordinates - Verbatim_3': 'lat_verbatim_3',
            'Longitude coordinates - Verbatim_3': 'long_verbatim_3',
            'Datum - Latitude, Longitude_3': 'lat_long_datum_3'
        }
