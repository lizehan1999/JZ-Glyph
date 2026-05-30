# Guangling Metadata Preprocessing

These scripts extract and normalize public Guangling Shenqi composition metadata.

Download Guangling Shenqi from the official forum release page:

```text
https://www.guanglingsan.com/thread-8041-1.html
```

After installation, locate your own Guangling Shenqi program root directory and copy out the `x.jdb` database file. The installation path depends on your operating system and installation choices. On one Windows machine, for example, the root directory looked like:

```text
C:\Users\<YOUR_USER_NAME>\AppData\Local\Programs\廣陵神器
```

In general, use the database file at:

```text
<GUANGLING_SHENQI_ROOT>\x.jdb
```

Typical flow:

```bash
python parse_x_jdb.py /path/to/x.jdb --outdir outputs/dump_x_jdb
python process_all_chars.py --input outputs/all_chars.json --output outputs/processed_all_chars.json
python generate_guangling_json.py --input outputs/final_matched_dataset.json --output outputs/GuangLing.json
```


