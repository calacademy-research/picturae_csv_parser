CSV parser
=========
This is a combination of cleaning scripts and serves as a staging ground for pre-processing 
imports and updates to the specify database. The main cleaning scripts are called via clean_client.py.

## Setup
1. install requirements:
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```
2.Define your database host and project list in the collection config file of choice. Collections currently
include IZ, botany, ICH as defined in the get_configs.py file. The project list will define subdirectories 
like this which will populate automatically upon first run of the clean_client.py file:
```
    csv_clean/
    ├── LabelLlama
    │    ├── input
    │    └── output
    ├── nfn
    │    ├── input
    │    └── output
    ├─ picturae
    │    ├── input
    │    └── output

```

## Client Usage:
The main clean_client.py has several core params, including "collection", "verbosity", "project". 
Each cleaning script has its own sub-parameters that are added when calling a particular script.

### example run for labelllama clean:
```
python clean_client.py -c Botany labelllama wash_idaho_llm.csv > llama_clean.txt 2>&1 &
```
### example run for picturae clean.
```
python clean_client.py -c Botany picturae > picturae_parse_log.txt  2>&1 &
```
For picturae there are optional TRUE/FALSE parameters -t, -f, -vr, which stand for tnrs_ignore, family_ignore, verify_region
Adding the -t flag will override the TNRS(Taxonomic Name Resolution Service) error raises, 
and -f will skip the error flag for rows in the family column left blank.
Finally -vr will enable error flags for lat/long coordinates that lie outside of regional boundaries.
```
python clean_client.py -c Botany picturae -t -f -vr > picturae_parse_log.txt  2>&1 &

```

### example run for nfn clean:
For nfn clean , you must set a csv path, set the ollama model version e.g "llama4:scout". 
Optional params include -hm setting hemisphere for lat/long normalization, verbosity. 
```
python clean_client.py -c Botany nfn socal-deserts-and-mountains-classifications.csv \                                                                                                                                           
    -m <ollama_model> -hm NorthWest -vvvv > nfn_clean_log.txt 2>&1 &
```

## Additional Utility Scripts:
Additional scripts for collection data management

### batch assembler
batch_assembler.py will repackage a csv and images into a folder 
e.g for OCR or Zooniverse transcription. 
In this case a subdirectory is defined for label llama ocr batches in the nfn input directory

```

python expedition_assembler.py -vvvv -pr nfn -cn labelllama_assemble/can_green_alaska.csv > expedition_transfer_log.txt 2>&1 &

```

### taxon_tools/BOT_TNRS.py
Queries the TNRS(Taxonomic Name Resolution Service) API for fuzzy matching 
and flagging mistakes in taxonomic data. It takes a list of full taxonomic names + an index.
It is called via the main function process_taxon_resolve(), which takes a small dataframe.

--https://github.com/ojalaquellueva/TNRSapi

--https://github.com/ojalaquellueva/TNRSbatch
