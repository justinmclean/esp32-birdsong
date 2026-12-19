# ESP32 Bird Song Spotter

The M5Stack CoreS3 listens through its built-in microphone, names the bird it hears every 1.5 s, and logs calls and bouts to the SD card. It knows 20 Sydney birds: Laughing Kookaburra, Australian Magpie, Noisy Miner, Galah, Sulphur-crested Cockatoo, Pied Currawong, Eastern Whipbird, Magpie-lark, Australian Raven, Pacific Koel, Red Wattlebird, Superb Fairywren, Grey Butcherbird, Crimson Rosella, Masked Lapwing, Silvereye, Noisy Friarbird, Willie Wagtail, Little Wattlebird and Australian King Parrot. Everything runs on the board, with no Wi-Fi.

![The app's main screen](docs/screen.png)

The model is split in two so birds can be added without retraining it:

- a **backbone** turns 3 s of sound into 176 numbers, once per window;
- **experts**, one per bird, turn those numbers into "this bird" or "none". All 20 are built in; more can be added on the SD card. Every expert runs on every window, and the most confident bird wins.

The write-up: [A bird song spotter on an ESP32-S3 that learns new birds without retraining](https://dev.to/justinmclean/a-bird-song-spotter-on-an-esp32-s3-that-learns-new-birds-without-retraining-593h).

## The model

The trained model is in this repo. The 8-bit backbone and 20 experts the app runs are in `app/generated/`, and the float checkpoints they were exported from are in `runs/birds/`: `model17.pt` (the backbone, trained on 17 birds) and `qexpert_model17_20_<bird>.pt` (the experts). Clone the repo and you can build the app without training anything.

The same files, with a model card, are on Hugging Face: [jmclean/esp32-birdsong](https://huggingface.co/jmclean/esp32-birdsong).

## Run it

With [PlatformIO](https://platformio.org):

```bash
cd app && pio run -t upload
```

Copy `app/generated/sd/birds` to the SD card as `/birds`, for the pictures. The app runs without the card, but then shows no pictures and keeps no log.

## What you see

The main page shows the bird heard now or last: a 140 px picture with its name, "Hearing now" with a confidence bar or "Heard HH:MM", and its calls and bouts today. Underneath are today's totals, a mic level bar, SD card status and the time. Tap the screen for today's counts for every bird, birds heard today first. Counts are reloaded from the SD card after a restart and reset at midnight.

## The log

Two files at the top of the SD card:

| File | One line per | Columns |
|---|---|---|
| `calls.csv` | call: windows naming the same bird at 0.6 or more, at least 2 in a row | start, bird, seconds, highest confidence |
| `bouts.csv` | bout: one bird's calls less than 30 s apart, written once 30 s pass with no call | start, bird, seconds, number of calls |

A lone window isn't logged: one window by itself is more often a mistake.

The clock is the CoreS3's real-time clock, set over USB (see Serial below).

## Serial

USB at 115200 baud. The app prints `READY` with the number of experts and birds, then a `W` line per window (seconds since start, the answer, its confidence, and the time spent on features and the model), and a `LOG` line for each line written to the card.

| Command | Effect |
|---|---|
| `t <seconds>` | Set the clock: local time as seconds since 1970 |
| `d` | Dump the last window: the audio, the model's 8-bit input and its answer |
| `s` | Screenshot: the screen's pixels |
| `l` | Switch between the main page and the list, as a tap does |

`training/app_check.py` sets the clock and checks the board's spectrogram and answer against Python on the same audio.

## Adding birds

To add a bird without reflashing, put its expert on the SD card: at start-up the app loads every expert in `/birds/experts`. An expert is two files with the same name:

- `NAME.espdl`, the expert, exported for this backbone;
- `NAME.txt`, its answers, one per line, with `none` last.

The pictures are `/birds/pics/<name>.jpg`, named as the `.txt` names the bird. The app checks each expert's input and output sizes and skips any that don't fit, with an `ERR expert` line on serial. It can't tell which backbone an expert was trained on. It has room for 32 experts and 64 birds. Don't put an expert for a built-in bird on the card: it loads a second time.

To make one: label and cut its recordings (see Training), train its expert with `train_experts.py`, export it with `export_experts.py`, and run `app_files.py --experts`. Experts for birds outside `app_files.py`'s `BUILTIN` list go to `app/generated/sd/birds/experts/` for the card. To build a bird in instead, add it to `BUILTIN` and to `app_images.py`'s lists, with a picture, and rebuild.

An expert must be trained on the backbone it runs with. A retrained backbone needs every expert retrained too.

## Training

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The 8-bit training layers and the ESP-PPQ export come from the [esp32-ai](https://github.com/justinmclean/esp32-ai) library (`src/espdl.py`), installed without its own dependencies so the versions below stay as they are. There are three environments:

- `.venv`, for training and the scripts that talk to the board:
  ```bash
  uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python --no-deps "esp32-ai @ git+https://github.com/justinmclean/esp32-ai@3a4f9ff"
  ```
- a BirdNET environment, for labelling: `uv venv -p python3.12 bn && uv pip install -p bn/bin/python birdnet==1.7.0` (the model, about 350 MB, downloads on first use);
- an ESP-PPQ environment for the export. The model was exported with `torch==2.15.0 esp-ppq==1.3.15 onnx==1.19.1 onnxscript==0.7.2 numpy==2.4.6` plus the esp32-ai library, the same as [esp32-diffusion](https://github.com/justinmclean/esp32-diffusion)'s `requirements.txt`.

The steps, for the original 8 birds:

1. **Download recordings** from xeno-canto (needs a free API key in `~/.xeno-canto-key`):
   ```bash
   python3 -I training/download.py data/birds/xc "Laughing Kookaburra=Dacelo novaeguineae" "Australian Magpie=Gymnorhina tibicen" ...
   ```
   About 1.4 GB for the 8 birds.
2. **Label every 3 s window with BirdNET**, one bird at a time, against all the birds in the set:
   ```bash
   bn/bin/python -I training/pick.py data/birds/scores/Galah.csv data/birds/xc/Galah/*.mp3
   ```
   BirdNET can't read about 6% of the files; they are listed in a `.skipped.txt` and left out.
3. **Download [ESC-50](https://github.com/karolpiczak/ESC-50)**, 2,000 everyday sounds, for "none" (CC BY-NC 3.0, about 850 MB unpacked), and label it with `pick.py` too, so clips with a bird in them are left out.
4. **Cut training windows**: a window is its recording's bird if BirdNET gives that bird 0.5 or more and no other bird 0.5, and "none" if no bird reaches 0.05:
   ```bash
   .venv/bin/python -I training/prepare.py data/birds/scores/{Laughing_Kookaburra,Australian_Magpie,Noisy_Miner,Galah,Sulphur-crested_Cockatoo,Pied_Currawong,Eastern_Whipbird,Magpie-lark}.csv --esc50 data/noise/ESC-50-master data/birds/scores/esc50.csv
   ```
5. **Train the backbone**: about 15 minutes on an Apple Silicon Mac for the 8 birds.
   ```bash
   .venv/bin/python training/train.py --width 2 --top 176 --save model4.pt
   ```
6. **Add birds**: download each set of new birds into its own folder, label them with `pick.py --new` (or `--new4`, `--new5`, `--new6`, which add each set to the birds scored), and cut them with `prepare.py --xc <folder> --out <folder>`, here `data/birds/new` and `data/birds/new4`.
7. **Train one expert per bird** on that backbone, in seconds each after one pass of the backbone over the training windows:
   ```bash
   .venv/bin/python training/train_experts.py runs/birds/model4.pt data/birds/new,data/birds/new4 model4_14
   ```
8. **Export** the backbone and the experts to 8-bit ESP-DL, with the ESP-PPQ environment. It checks the 8-bit backbone and experts against float on test windows from every bird:
   ```bash
   <ESP-PPQ env>/bin/python training/export_experts.py runs/birds/model4.pt model4_14 runs/birds/split
   ```
9. **Make the app's files**: the backbone and built-in experts, the mel filterbank, and the pictures:
   ```bash
   .venv/bin/python training/app_files.py runs/birds/split --experts
   uv run --no-project --with pillow python training/app_images.py
   ```

The app runs the 17-bird backbone, `model17.pt`, trained with `--birds` and `--extra` for sets 2 to 4, with 20 experts (`model17_20`). Run through ESP-PPQ's 8-bit simulation on the Mac, the export agrees with float on 91.3% of 1,000 test windows: 76.0% right against 78.1%.

The test set is every recording by one recordist in five (chosen by a hash of the name), so tests measure recordists the model never heard. ESC-50's fold 1 is the test noise.

To bring added birds into the backbone, retrain it with `train.py --birds "..." --extra <folder>` (34 minutes for 17 birds on an Apple Silicon Mac, about 3 minutes more per bird), then train and export every expert again on it.

`stream_test.py` tests a backbone and experts the way the app runs: whole test recordings, a window every 1.5 s, calls of 2 windows or more, and false alarms per hour of background.

## Measured

| | |
|---|---|
| Model | 95,513 parameters, 22.1 M multiply-adds per window, 109 KB at 8 bits |
| Time per window, one core | spectrogram 145 ms, model 61 ms; a window every 1.5 s |
| Accuracy, held-out recordists | 90.9% (float); 6.0% of background windows named as a bird |
| Board against Python, same audio | all 19,072 input values equal or within 1; same answer |
| 16 held-out 12 s clips from a speaker | 14 of 16 found; with the 2-window rule, 12 found and 2 wrong calls |
| Each added expert on the board | about 0.1 ms per window, 3.6 KB of memory |

These were measured on the 8-bird backbone. `benchmarks/bird_model` times the model on the board, and `benchmarks/expert_cost` the cost of each expert.

## Licences

- **Code** is MIT ([LICENSE](LICENSE)).
- **The trained model** is CC BY-NC 4.0 ([MODEL_LICENSE](MODEL_LICENSE)): the training recordings carry Non-Commercial terms.
- **Recordings** are from [xeno-canto](https://xeno-canto.org), each under its own Creative Commons licence, many No Derivatives or Non-Commercial. They are used for training only and are not in this repo; [CREDITS.csv](CREDITS.csv) lists each one's recordist, licence and link.
- **ESC-50** is CC BY-NC 3.0.
- **Pictures** are from Wikimedia Commons, public domain, CC0 or CC BY. The sources and credits are in [IMAGES.md](IMAGES.md).

## Files

| Path | What it is |
|---|---|
| `app/src/main.cpp` | Mic, spectrogram, backbone and experts, calls and bouts, screen, SD card and serial |
| `app/src/dl_ops.cpp` | Links in only the 3 ESP-DL operators the model uses (Conv, Relu, GlobalAveragePool), which keeps the app small |
| `app/platformio.ini` | Build settings; embeds the backbone and the 20 experts from `app/generated/` |
| `app/generated/` | The 8-bit model, filterbank, thumbnails and pictures, made by `training/app_files.py` and `app_images.py` |
| `training/` | Download, labelling, training, export and tests |
| `runs/birds/` | The float backbone and experts the app was exported from |
| `benchmarks/` | Board timings for the model and for experts |
